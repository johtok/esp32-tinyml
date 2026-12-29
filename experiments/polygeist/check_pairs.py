#!/usr/bin/env python3
"""Exhaustive signed-byte residual check for host-compiled kernels."""
import argparse
import ctypes
from pathlib import Path
import re
import numpy as np


def mulq(v, m, shift):
    assert shift <= 0
    hi = (v * m + (1 << 30)) >> 31
    right = -shift
    mask = (1 << right) - 1
    return (hi >> right) + ((hi & mask) > ((mask >> 1) + (hi < 0)))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('out', type=Path, help='emit.sh output with host-compiled shared libraries added')
    group = p.add_mutually_exclusive_group()
    group.add_argument('--rust-mlir', action='store_true', help='check the three optimized-input Rust variants instead of C')
    group.add_argument('--rust-o0', action='store_true', help='check the three unoptimized-input Rust variants instead of C')
    args = p.parse_args()
    spec = (args.out / 'residual.c').read_text()
    lhs = np.repeat(np.arange(-128, 128, dtype=np.int64), 256)
    rhs = np.tile(np.arange(-128, 128, dtype=np.int64), 256)
    kernels = re.findall(r'^RESIDUAL\((\d+), (\d+), (.+)\)$', spec, re.M)
    assert len(kernels) == 10
    if args.rust_o0:
        backends = ('rust_o0_llvm', 'rust_o0_mlir', 'rust_o0_promote')
    elif args.rust_mlir:
        backends = ('rustc', 'rust_llvm', 'rust_mlir')
    else:
        backends = ('clang', 'polygeist')
    for backend in backends:
        lib = ctypes.CDLL(str((args.out / f'{backend}-host.so').resolve()))
        for i, size, row in kernels:
            n = int(size)
            am, ash, az, bm, bsh, bz, om, osh, oz = map(int, row.split(', '))
            accum = mulq((lhs-az) << 20, am, -ash) + mulq((rhs-bz) << 20, bm, -bsh)
            want = np.clip(mulq(accum, om, -osh) + oz, -128, 127).astype(np.int8)
            f = getattr(lib, f'{backend}_{i}')
            f.argtypes = [ctypes.c_void_p] * 3
            f.restype = None
            for at in range(0, len(want), n):
                k = min(n, len(want)-at)
                a = np.zeros(n, dtype=np.int8)
                b = np.zeros(n, dtype=np.int8)
                got = np.zeros(n, dtype=np.int8)
                a[:k], b[:k] = lhs[at:at+k], rhs[at:at+k]
                f(a.ctypes.data, b.ctypes.data, got.ctypes.data)
                if not np.array_equal(got[:k], want[at:at+k]):
                    raise RuntimeError(f'{backend}_{i}: {np.count_nonzero(got[:k] != want[at:at+k])} mismatches at input block {at}')
        print(f'{backend}: all {len(kernels)*65536:,} residual input pairs matched')


if __name__ == '__main__':
    main()
