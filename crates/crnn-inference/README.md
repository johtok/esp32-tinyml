# tinyml-crnn

A heap-free, `no_std` 1,000,747-parameter audio CRNN. The packaged INT8 model classifies synthetic rising chirps, falling chirps, and noise. It is not a general audio classifier.

```rust
use tinyml_crnn::{audio, classify};

let pcm = [0u8; audio::PCM_BYTES]; // 2048 little-endian i16 samples at 16 kHz
let scores = classify(&audio::features(&pcm));
assert_eq!(scores.len(), 3); // rising, falling, noise; logits scaled by 1000
```

The default CPU-only build works without ESP dependencies. `c3` puts the dot kernel in IRAM and needs the ESP32-C3 Rust target. `s3` assembles an ESP32-S3 SIMD kernel and needs `xtensa-esp32s3-elf-gcc` on `PATH`. Do not enable both target features together. The main repository includes firmware and training/verification scripts.

These weights were trained for this project using generated audio fixtures. MIT licensed.
