#!/usr/bin/env python3
"""Generate C and a checked Rust dispatcher from MCUNet's fixed residual ops."""
import argparse
import math
from pathlib import Path
import re

HEADER = r'''
/* Exact LiteRT integer residual add, generated for one fixed graph. */
#ifndef PREFIX
#define PREFIX residual_
#endif
#define JOIN_(a,b) a##b
#define JOIN(a,b) JOIN_(a,b)
#define FN(i) JOIN(PREFIX,i)
typedef signed char i8;
typedef signed int i32;
typedef unsigned int u32;
typedef signed long long i64;
/* All residual scales in this checkpoint have a non-positive exponent.
 * Spelling these as compile-time constants lets either C frontend fold shifts. */
#define HI(x,m) ((i32)(((i64)(x)*(i64)(m) + 1073741824LL) >> 31))
/* Use explicit 0/1: the archived frontend incorrectly sign-extends implicit
 * boolean-to-int conversions to -1. This preserves the C semantics. */
#define RSHIFT(x,k) (((x) >> (k)) + ((((x) & (i32)((1u << (k))-1u)) > (i32)(((1u << (k))-1u) >> 1) + ((x) < 0 ? 1 : 0)) ? 1 : 0))
#define TERM(x,m,k,z) RSHIFT(HI(((i32)(x) - (z)) * 1048576, m), k)
#define RESIDUAL(index,n,am,as,az,bm,bs,bz,om,os,oz) \
void FN(index)(const i8 * restrict a, const i8 * restrict b, i8 * restrict out) { \
    for (i32 i = 0; i < (n); ++i) { \
        i32 v = TERM(a[i], am, as, az) + TERM(b[i], bm, bs, bz); \
        i32 hi = HI(v, om); \
        i32 x = RSHIFT(hi, os) + (oz); \
        out[i] = (i8)(x < -128 ? -128 : x > 127 ? 127 : x); \
    } \
}
'''


RUST_HEADER = '''\
#![no_std]

#[inline(always)]
fn mul_q<const M: i32, const K: u32>(x: i32) -> i32 {
    let hi = ((i64::from(x) * i64::from(M) + (1 << 30)) >> 31) as i32;
    let mask = ((1u32 << K) - 1) as i32;
    (hi >> K) + i32::from((hi & mask) > ((mask >> 1) + i32::from(hi < 0)))
}
'''


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('graph', type=Path)
    p.add_argument('out', type=Path)
    p.add_argument('--rust-mlir', action='store_true')
    args = p.parse_args()
    kernels = []
    lines = (line.strip() for line in args.graph.read_text().splitlines() if line.strip().startswith('Op::'))
    for i, line in enumerate(lines):
        if line.startswith('Op::Add'):
            shape = re.findall(r'T\((\d+), (\d+), (\d+), (\d+)\)', line)
            quant = re.findall(r'\((-?\d+), (-?\d+), (-?\d+)\)', line.split('Add {', 1)[1])
            assert len(shape) == len(quant) == 3
            n = math.prod(map(int, shape[0][1:]))
            assert all(math.prod(map(int, s[1:])) == n for s in shape)
            q = [(int(m), -int(s), int(z)) for m, s, z in quant]
            assert all(0 <= s <= 31 and m >= 0 and -128 <= z <= 127 for m, s, z in q)
            kernels.append((i, n, q))
    assert len(kernels) == 10
    args.out.mkdir(parents=True, exist_ok=True)
    c = [HEADER]
    rust = ['unsafe extern "C" {']
    rust_kernels = [RUST_HEADER]
    backends = [('L', 'polygeist_'), ('H', 'clang_')]
    if args.rust_mlir:
        backends += [('R', 'rustc_'), ('E', 'rust_llvm_'), ('M', 'rust_mlir_'),
                     ('U', 'rust_o0_llvm_'), ('W', 'rust_o0_mlir_'), ('T', 'rust_o0_promote_')]
    for i, n, q in kernels:
        terms = ', '.join(str(x) for t in q for x in t)
        c.append(f'RESIDUAL({i}, {n}, {terms})')
        for _, prefix in backends:
            rust.append(f'    fn {prefix}{i}(a: *const i8, b: *const i8, out: *mut i8);')
        if args.rust_mlir:
            (am, ak, az), (bm, bk, bz), (om, ok, oz) = q
            rust_kernels.append(f'''
#[no_mangle]
pub extern "C" fn rustc_{i}(a: &[i8; {n}], b: &[i8; {n}], out: &mut [i8; {n}]) {{
    for i in 0..{n} {{
        let va = mul_q::<{am}, {ak}>((i32::from(a[i]) - ({az})) << 20);
        let vb = mul_q::<{bm}, {bk}>((i32::from(b[i]) - ({bz})) << 20);
        out[i] = (mul_q::<{om}, {ok}>(va + vb) + ({oz})).clamp(-128, 127) as i8;
    }}
}}
''')
    rust.extend(['}',
        'pub fn residual(backend: u8, work: &mut tinyml_mcunet::AddWork<\'_>) -> bool {',
        '    let f = match (backend, work.index, work.output.len(), work.quant) {'])
    for i, n, q in kernels:
        native = tuple((m, -s, z) for m,s,z in q)
        qpat = '[' + ', '.join(str(x) for x in native) + ']'
        for mode, prefix in backends:
            rust.append(f"        (b'{mode}', {i}, {n}, {qpat}) => {prefix}{i},")
    rust.extend(['        _ => return false,', '    };',
        '    if work.a.len() != work.output.len() || work.b.len() != work.output.len() { return false; }',
        '    // The Rust graph executor guarantees disjoint input/output regions.',
        '    unsafe { f(work.a.as_ptr(), work.b.as_ptr(), work.output.as_mut_ptr()); }',
        '    true', '}'])
    (args.out / 'residual.c').write_text('\n'.join(c) + '\n')
    (args.out / 'residual.rs').write_text('\n'.join(rust) + '\n')
    if args.rust_mlir:
        (args.out / 'residual-kernels.rs').write_text('\n'.join(rust_kernels) + '\n')


if __name__ == '__main__':
    main()
