#![no_std]
//! Fixed-graph, heap-free INT8 execution of the public MCUNet-in4 checkpoint.

mod graph;
pub use graph::{ARENA_BYTES, OUTPUT_SCALE, OUTPUT_ZERO_POINT, PARAMETERS, WEIGHT_BYTES};
pub const SIDE: usize = 160;
pub const INPUT_BYTES: usize = SIDE * SIDE * 3;
pub const CLASSES: usize = 1000;

#[derive(Clone, Copy)]
struct T(usize, usize, usize, usize);
impl T {
    fn size(self) -> usize {
        self.1 * self.2 * self.3
    }
}
struct Conv {
    depthwise: bool,
    kh: usize,
    kw: usize,
    sy: usize,
    sx: usize,
    w: usize,
    q: usize,
    zero: i32,
    lo: i32,
    hi: i32,
}
struct Add {
    a: (i32, i32, i32),
    b: (i32, i32, i32),
    out: (i32, i32, i32),
}
enum Op {
    Pad(T, T, usize, usize, i8),
    Conv(T, T, Conv),
    Add(T, T, T, Add),
    Average(T, T),
}

#[repr(C, align(16))]
struct Aligned<const N: usize>([u8; N]);
static MODEL: Aligned<WEIGHT_BYTES> = Aligned(*include_bytes!("../model/weights.bin"));

/// The packaged weights, as little-endian bytes. May be copied into faster memory.
pub fn model_bytes() -> &'static [u8; WEIGHT_BYTES] {
    &MODEL.0
}

/// An overridable signed, equal-length INT8 dot product for pointwise convolutions.
/// Backends must handle any alignment (or use the scalar fallback when unaligned).
pub trait Dot {
    fn dot(weights: &[u8], input: &[i8]) -> i32;
}
pub struct Scalar;
impl Dot for Scalar {
    #[inline]
    fn dot(weights: &[u8], input: &[i8]) -> i32 {
        let mut acc = [0; 8];
        let mut w = weights.chunks_exact(8);
        let mut v = input.chunks_exact(8);
        for (w, v) in w.by_ref().zip(v.by_ref()) {
            for i in 0..8 {
                acc[i] += w[i] as i8 as i32 * v[i] as i32;
            }
        }
        acc.iter().sum::<i32>()
            + w.remainder()
                .iter()
                .zip(v.remainder())
                .map(|(&w, &v)| w as i8 as i32 * v as i32)
                .sum::<i32>()
    }
}

/// Convert interleaved RGB bytes to the model's signed input representation.
/// The caller must resize and center-crop the image to 160×160 first.
pub fn quantize_rgb(rgb: &[u8; INPUT_BYTES], out: &mut [i8; INPUT_BYTES]) {
    for (dst, &src) in out.iter_mut().zip(rgb) {
        *dst = (i16::from(src) - 128) as i8;
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ArenaTooSmall;

/// Run the built-in scalar kernels on a pre-quantized NHWC image.
pub fn run<'a>(
    input: &[i8; INPUT_BYTES],
    arena: &'a mut [i8],
) -> Result<&'a [i8; CLASSES], ArenaTooSmall> {
    run_with::<Scalar>(input, arena, model_bytes())
}

/// Run with a custom dot kernel and optionally a staged copy of `model_bytes()`.
/// The weights must be an unmodified copy of the bundled model.
pub fn run_with<'a, K: Dot>(
    input: &[i8; INPUT_BYTES],
    arena: &'a mut [i8],
    weights: &[u8; WEIGHT_BYTES],
) -> Result<&'a [i8; CLASSES], ArenaTooSmall> {
    input_buffer(arena)?.copy_from_slice(input);
    run_preloaded::<K>(arena, weights)
}

/// Fill the model's input directly to avoid an extra image buffer.
pub fn input_buffer(arena: &mut [i8]) -> Result<&mut [i8; INPUT_BYTES], ArenaTooSmall> {
    if arena.len() < ARENA_BYTES {
        return Err(ArenaTooSmall);
    }
    let offset = graph::INPUT_T.0;
    Ok((&mut arena[offset..offset + INPUT_BYTES])
        .try_into()
        .unwrap())
}

/// Same as `run_with`, but input has already been written using `input_buffer`.
pub fn run_preloaded<'a, K: Dot>(
    arena: &'a mut [i8],
    weights: &[u8; WEIGHT_BYTES],
) -> Result<&'a [i8; CLASSES], ArenaTooSmall> {
    if arena.len() < ARENA_BYTES {
        return Err(ArenaTooSmall);
    }
    for op in &graph::OPS {
        match *op {
            Op::Pad(a, b, top, left, zp) => {
                let (src, _, dst) = buffers(arena, a, a, b);
                dst.fill(zp);
                for y in 0..a.1 {
                    let row = a.2 * a.3;
                    let start = ((y + top) * b.2 + left) * b.3;
                    dst[start..start + row].copy_from_slice(&src[y * row..(y + 1) * row]);
                }
            }
            Op::Conv(a, b, ref x) => {
                let (src, _, dst) = buffers(arena, a, a, b);
                conv::<K>(a, b, src, dst, x, weights);
            }
            Op::Add(a, b, c, ref x) => {
                let (a, b, dst) = buffers(arena, a, b, c);
                for ((&a, &b), dst) in a.iter().zip(b).zip(dst) {
                    let a = mul_q((i32::from(a) - x.a.2) << 20, x.a.0, x.a.1);
                    let b = mul_q((i32::from(b) - x.b.2) << 20, x.b.0, x.b.1);
                    *dst = clamp(mul_q(a + b, x.out.0, x.out.1) + x.out.2, -128, 127);
                }
            }
            Op::Average(a, b) => {
                let (src, _, dst) = buffers(arena, a, a, b);
                let count = (a.1 * a.2) as i32;
                for (i, dst) in dst.iter_mut().enumerate() {
                    let sum: i32 = src[i..].iter().step_by(a.3).map(|&x| i32::from(x)).sum();
                    *dst = ((sum + (if sum < 0 { -count / 2 } else { count / 2 })) / count) as i8;
                }
            }
        }
    }
    let off = graph::OUTPUT_T.0;
    Ok(arena[off..off + CLASSES].try_into().unwrap())
}

fn buffers(arena: &mut [i8], a: T, b: T, c: T) -> (&[i8], &[i8], &mut [i8]) {
    let (left, rest) = arena.split_at_mut(c.0);
    let (out, right) = rest.split_at_mut(c.size());
    fn region<'a>(left: &'a [i8], right: &'a [i8], base: usize, t: T) -> &'a [i8] {
        if t.0 < left.len() {
            &left[t.0..t.0 + t.size()]
        } else {
            let start = t.0 - base;
            &right[start..start + t.size()]
        }
    }
    (
        region(left, right, c.0 + c.size(), a),
        region(left, right, c.0 + c.size(), b),
        out,
    )
}

#[inline(always)]
fn clamp(v: i32, lo: i32, hi: i32) -> i8 {
    v.max(lo).min(hi) as i8
}

#[inline(always)]
fn mul_q(x: i32, m: i32, s: i32) -> i32 {
    // gemmlowp's saturating rounding doubling high mul + rounding divide by power of two.
    let prod = i64::from(x.wrapping_shl(s.max(0) as u32)) * i64::from(m);
    let hi = ((prod + (1 << 30)) >> 31) as i32;
    let right = (-s).max(0) as u32;
    let mask = ((1u32 << right) - 1) as i32;
    let threshold = (mask >> 1) + i32::from(hi < 0);
    (hi >> right) + i32::from((hi & mask) > threshold)
}

#[inline(always)]
fn read_word(bytes: &[u8], i: usize) -> i32 {
    i32::from_le_bytes(bytes[i..i + 4].try_into().unwrap())
}

fn conv<K: Dot>(a: T, b: T, src: &[i8], dst: &mut [i8], x: &Conv, bytes: &[u8]) {
    let row = x.kh * x.kw * a.3;
    let w = &bytes[x.w..x.w + row * if x.depthwise { 1 } else { b.3 }];
    let q = &bytes[x.q..x.q + b.3 * 12];
    for (y, outrow) in dst.chunks_exact_mut(b.2 * b.3).enumerate() {
        for (col, out) in outrow.chunks_exact_mut(b.3).enumerate() {
            let start = (y * x.sy * a.2 + col * x.sx) * a.3;
            if !x.depthwise && x.kh == 1 && x.kw == 1 {
                let v = &src[start..start + a.3];
                for ((slot, w), q) in out
                    .iter_mut()
                    .zip(w.chunks_exact(a.3))
                    .zip(q.chunks_exact(12))
                {
                    let acc = read_word(q, 0) + K::dot(w, v);
                    *slot = clamp(
                        mul_q(acc, read_word(q, 4), read_word(q, 8)) + x.zero,
                        x.lo,
                        x.hi,
                    );
                }
                continue;
            }
            for (co, (slot, q)) in out.iter_mut().zip(q.chunks_exact(12)).enumerate() {
                let mut acc = read_word(q, 0);
                for dy in 0..x.kh {
                    let pixel = start + dy * a.2 * a.3;
                    let offset = dy * x.kw * a.3;
                    if x.depthwise {
                        for dx in 0..x.kw {
                            let i = dx * a.3 + co;
                            acc += src[pixel + i] as i32 * w[offset + i] as i8 as i32;
                        }
                    } else {
                        let offset = co * row + offset;
                        let n = x.kw * a.3;
                        acc += K::dot(&w[offset..offset + n], &src[pixel..pixel + n]);
                    }
                }
                *slot = clamp(
                    mul_q(acc, read_word(q, 4), read_word(q, 8)) + x.zero,
                    x.lo,
                    x.hi,
                );
            }
        }
    }
}

#[cfg(test)]
extern crate std;
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lite_rt_reference() {
        let golden_inputs = include_bytes!("../model/test-input.bin");
        let golden_outputs = include_bytes!("../model/test-output.bin");
        let mut arena = std::vec![0; ARENA_BYTES];
        let mut input = [0i8; INPUT_BYTES];
        for (raw, expected) in golden_inputs
            .chunks_exact(INPUT_BYTES)
            .zip(golden_outputs.chunks_exact(CLASSES))
        {
            for (a, &b) in input.iter_mut().zip(raw) {
                *a = b as i8;
            }
            let out = run(&input, &mut arena).unwrap();
            let errors = out
                .iter()
                .zip(expected)
                .filter(|&(a, b)| *a != *b as i8)
                .count();
            assert_eq!(errors, 0, "different quantized logits");
        }
    }
}
