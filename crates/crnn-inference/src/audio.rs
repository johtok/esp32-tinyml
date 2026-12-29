//! Log-peak spectrum frontend shared with the NumPy reference in train.py.
use super::{BANDS, FRAMES, INPUT};

const WINDOW: usize = 256;
pub const PCM_BYTES: usize = FRAMES * WINDOW * 2;

/// Encode a 128 ms, 16 kHz, mono signed 16-bit little-endian PCM clip.
pub fn features(pcm: &[u8; PCM_BYTES]) -> [i8; INPUT] {
    let mut twiddle = [(0.0, 0.0); WINDOW / 2];
    let mut hann = [0.0; WINDOW];
    for (i, dst) in twiddle.iter_mut().enumerate() {
        let angle = -core::f32::consts::TAU * i as f32 / WINDOW as f32;
        let (sin, cos) = libm::sincosf(angle);
        *dst = (cos, sin);
    }
    for (i, dst) in hann.iter_mut().enumerate() {
        *dst = (0.5 - 0.5 * libm::cosf(core::f32::consts::TAU * i as f32 / (WINDOW - 1) as f32))
            / 32768.0;
    }
    let mut bands = [0.0f32; INPUT];
    let mut peak = 1.0f32;
    for (frame, dst) in pcm
        .chunks_exact(WINDOW * 2)
        .zip(bands.chunks_exact_mut(BANDS))
    {
        let mut f = [(0.0f32, 0.0f32); WINDOW];
        for (i, pair) in frame.chunks_exact(2).enumerate() {
            f[(i as u8).reverse_bits() as usize].0 =
                i16::from_le_bytes([pair[0], pair[1]]) as f32 * hann[i];
        }
        let mut len = 2;
        while len <= WINDOW {
            let mid = len / 2;
            for block in f.chunks_exact_mut(len) {
                let (lo, hi) = block.split_at_mut(mid);
                for (j, (a, b)) in lo.iter_mut().zip(hi).enumerate() {
                    let (r, i) = twiddle[j * WINDOW / len];
                    let vr = r * b.0 - i * b.1;
                    let vi = r * b.1 + i * b.0;
                    *b = (a.0 - vr, a.1 - vi);
                    *a = (a.0 + vr, a.1 + vi);
                }
            }
            len *= 2;
        }
        for (freq, dst) in f[1..=WINDOW / 2].chunks_exact(8).zip(dst) {
            let max_square = freq.iter().map(|(r, i)| r * r + i * i).fold(0.0, f32::max);
            *dst = libm::log1pf(2.0 * libm::sqrtf(max_square));
            peak = peak.max(*dst);
        }
    }
    bands.map(|x| (x / peak * 127.0 + 0.5) as i8)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pcm_features_match_numpy() {
        let pcm = include_bytes!("../model/pcm.bin");
        let golden = include_bytes!("../model/features.bin");
        assert_eq!(pcm.len() / PCM_BYTES, golden.len() / INPUT);
        for (raw, expected) in pcm.chunks_exact(PCM_BYTES).zip(golden.chunks_exact(INPUT)) {
            let got = features(raw.try_into().unwrap());
            assert!(got.iter().zip(expected).all(|(&x, &y)| x == y as i8));
        }
    }
}
