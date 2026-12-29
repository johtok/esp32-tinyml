#![no_std]

pub mod audio;

pub const BANDS: usize = 16;
pub const FRAMES: usize = 8;
pub const INPUT: usize = BANDS * FRAMES;
const CHANNELS: usize = 32;
const FLAT: usize = CHANNELS * BANDS / 4;
const H: usize = 936;
const PADDED_H: usize = H.next_multiple_of(16);
const CLASSES: usize = 3;
const IH: usize = CHANNELS * 4;
const HH: usize = IH + H * FLAT;
const HEAD: usize = HH + H * PADDED_H;
pub const WEIGHTS_BYTES: usize = HEAD + CLASSES * PADDED_H;
const WEIGHTS: usize = WEIGHTS_BYTES;
pub const PARAMETERS: usize = IH + H * (FLAT + H) + CLASSES * H + CHANNELS + 2 * H + CLASSES;

#[repr(C, align(16))]
struct Aligned<T>(T);

static W: Aligned<[u8; WEIGHTS]> = Aligned(*include_bytes!("../model/weights.bin"));
static S: &[u8; (4 + CHANNELS + H + CLASSES) * 4] = include_bytes!("../model/scales.bin");

#[inline(always)]
fn scalar(n: usize) -> f32 {
    f32::from_le_bytes(S[n * 4..n * 4 + 4].try_into().unwrap())
}

#[inline(always)]
fn dot(w: &[u8], x: &[i8]) -> i32 {
    w.iter()
        .zip(x)
        .map(|(&w, &x)| w as i8 as i32 * x as i32)
        .sum()
}

#[cfg(feature = "s3")]
unsafe extern "C" {
    fn crnn_dot16(weights: *const u8, input: *const i8, blocks: usize) -> i32;
}

/// Use the S3 vector unit for equally sized, 16-byte-aligned buffers.
/// Returns `None` when a caller must use an unaligned scalar fallback.
#[cfg(feature = "s3")]
pub fn s3_dot(weights: &[u8], input: &[i8]) -> Option<i32> {
    if weights.len() != input.len()
        || input.len() % 16 != 0
        || weights.as_ptr() as usize % 16 != 0
        || input.as_ptr() as usize % 16 != 0
    {
        return None;
    }
    if input.is_empty() {
        return Some(0);
    }
    // Each vector load stays within the aligned slices.
    Some(unsafe { crnn_dot16(weights.as_ptr(), input.as_ptr(), input.len() / 16) })
}

#[cfg_attr(feature = "c3", esp_hal::ram)]
fn dot_aligned<const N: usize>(weights: &[u8], input: &Aligned<[i8; N]>) -> i32 {
    #[cfg(feature = "s3")]
    {
        debug_assert_eq!(weights.len(), N);
        debug_assert_eq!(weights.as_ptr() as usize % 16, 0);
        // Both arrays are 16-byte aligned, and their full lengths are accessible.
        unsafe { crnn_dot16(weights.as_ptr(), input.0.as_ptr(), N / 16) }
    }
    #[cfg(not(feature = "s3"))]
    {
        let mut acc = [0; 8];
        for (w, x) in weights.chunks_exact(8).zip(input.0.chunks_exact(8)) {
            for i in 0..8 {
                acc[i] += w[i] as i8 as i32 * x[i] as i32;
            }
        }
        acc.iter().sum()
    }
}

#[inline(always)]
fn relu(x: f32) -> i8 {
    (x.clamp(0.0, 127.0) + 0.5) as i8
}

/// One CONV -> recurrent sequence -> 3 logits (scaled by 1000).
/// Weights live in memory-mapped flash; a clip starts from zero recurrent state.
pub fn classify(input: &[i8; INPUT]) -> [i32; CLASSES] {
    classify_inner(input, &W.0, false)
}

fn recurrent(
    c: &Aligned<[i8; FLAT]>,
    h: &Aligned<[i8; PADDED_H]>,
    weights: &[u8; WEIGHTS],
    first: usize,
    out: &mut [i8],
) {
    let (si, sh) = (scalar(1), scalar(2));
    for (j, dst) in (first..).zip(out) {
        let a = dot_aligned(&weights[IH + j * FLAT..][..FLAT], c);
        let b = dot_aligned(&weights[HH + j * PADDED_H..][..PADDED_H], h);
        *dst = relu(a as f32 * si + b as f32 * sh + scalar(4 + CHANNELS + j));
    }
}

fn classify_inner(input: &[i8; INPUT], weights: &[u8; WEIGHTS], _dual: bool) -> [i32; CLASSES] {
    let (sc, so) = (scalar(0), scalar(3));
    let mut h = Aligned([0; PADDED_H]);
    let mut next = Aligned([0; PADDED_H]);
    let mut c = Aligned([0; FLAT]);
    for frame in input.chunks_exact(BANDS) {
        for k in 0..CHANNELS {
            for (p, subband) in frame.chunks_exact(4).enumerate() {
                c.0[k * (BANDS / 4) + p] =
                    relu(dot(&weights[k * 4..][..4], subband) as f32 * sc + scalar(4 + k));
            }
        }
        #[cfg(feature = "s3")]
        if _dual {
            dual::layer(&c, &h, weights, &mut next.0[..H]);
        } else {
            recurrent(&c, &h, weights, 0, &mut next.0[..H]);
        }
        #[cfg(not(feature = "s3"))]
        recurrent(&c, &h, weights, 0, &mut next.0[..H]);
        core::mem::swap(&mut h, &mut next);
    }
    core::array::from_fn(|k| {
        let d = dot_aligned(&weights[HEAD + k * PADDED_H..][..PADDED_H], &h);
        (d as f32 * so * (1000.0 / 127.0) + scalar(4 + CHANNELS + H + k)) as i32
    })
}

#[cfg(feature = "s3")]
pub mod dual;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matches_independent_numpy_reference() {
        let features = include_bytes!("../model/features.bin");
        let logits = include_bytes!("../model/logits.bin");
        assert_eq!(features.len() / INPUT, 12);
        for (i, features) in features.chunks_exact(INPUT).enumerate() {
            let result = classify(&core::array::from_fn(|j| features[j] as i8));
            for (k, &got) in result.iter().enumerate() {
                let offset = (3 * i + k) * 4;
                let expected = i32::from_le_bytes(logits[offset..offset + 4].try_into().unwrap());
                assert!(
                    (got - expected).abs() <= 1,
                    "fixture {i}, logit {k}: {got} vs {expected}"
                );
            }
            assert_eq!(
                result.iter().enumerate().max_by_key(|(_, a)| *a).unwrap().0,
                i / 4
            );
        }
    }
}
