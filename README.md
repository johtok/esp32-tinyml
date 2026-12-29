# ESP32 TinyML in Rust

Two reusable `no_std` crates with bundled INT8 weights:

| Crate | Task | Parameters |
|---|---|---:|
| [`tinyml-crnn`](crates/crnn-inference) | Audio CRNN with 16 kHz PCM frontend | 1,000,747 |
| [`tinyml-mcunet`](crates/mcunet-inference) | MCUNet-in4 whole-image ImageNet classification | 1,721,936 |

Use them from Git now, or from crates.io once published:

```toml
[dependencies]
tinyml-crnn = { git = "https://github.com/johtok/esp32-tinyml", tag = "v0.1.0" }
tinyml-mcunet = { git = "https://github.com/johtok/esp32-tinyml", tag = "v0.1.0" }
```

Run the host reference tests with `cargo test --workspace --release --locked`.

## Vision: MCUNet-in4

The original portable Rust release matched all 1,000 LiteRT reference logits on two ESP32-S3 test images at **8.15 s/image**. The optional [measured ESP-NN firmware](PERFORMANCE.md) runs the same checkpoint at **0.636 s/image** (0.788 s including USB; **0.606 s** with specialized Rust residual adds) using both cores, larger cache, and 80 MHz octal PSRAM. It accepts one 160×160 RGB crop at a time. This runtime uses a 969,408-byte activation arena and 1,850,704 bytes for weights, both placed in PSRAM on the S3. It does **not** fit the C3 with the current arena planner.

For comparison, the companion [`esp32-tinyml-experiments`](../esp32-tinyml-experiments) repository benchmarks the exact same MCUNet-in4 `160×160` INT8 model on **`esp-dl v3.3.18`**:
- **207.5 ms** dual-core / **268.4 ms** single-core (default `int0`, exact graph)
- **179.5 ms** dual-core / **243.1 ms** single-core (192 KB internal SRAM, exact graph)
- **133.5 ms** dual-core / **176.4 ms** single-core (192 KB SRAM, 16-byte aligned, fused `Relu` ceiling — requires ReLU fine-tuning or `Clip(0,6)` epilogue fusion to preserve original accuracy)

To restore the `esp32-crnn` vision or audio firmware onto a board currently running `esp-dl`, flash `s3-vision-rust-mlir.bin` (or `s3.bin` for audio) at offset `0x0` with `esptool`.

```bash
./build-firmware.sh s3-vision
# Flash s3-vision.bin at offset 0; this replaces the S3 audio firmware.
python vision_usb.py /dev/serial/by-id/YOUR_S3_PORT             # run parity fixtures
python vision_usb.py /dev/serial/by-id/YOUR_S3_PORT image.rgb   # raw 160×160 interleaved RGB
```

Vision sends `MCU4` + 76,800 unsigned RGB bytes. Its reply is `MCU4` + little-endian `u32` elapsed microseconds + 1,000 signed INT8 logits. The C3 still runs the audio firmware. Flash the `s3` build to switch the S3 back to audio. The MCUNet crate README documents checkpoint provenance and export.

## Audio: CRNN

A trained, **1,000,747-parameter** CRNN runs locally on both tested USB-connected boards. The demo distinguishes rising chirp, falling chirp, and noise. These synthetic classes are a hardware validation set, **not** a production audio tagging model. No live microphone is configured. The board accepts audio over USB and runs both the FFT frontend and the CRNN.

| Board | Runtime | Median, 12 PCM fixtures |
|---|---|---:|
| ESP32-S3 | Rust `esp-hal`, 240 MHz, dual core, 16-lane INT8 SIMD, weights staged in octal PSRAM | 244.216 ms |
| ESP32-C3 | Rust RTIC inference task, 160 MHz, unrolled IRAM dot product, memory-mapped flash weights | 500.682 ms |

Both matched all 12 reference logits. These timings include the on-board FFT and inference but exclude USB transfer. Clips are 128 ms each, so neither board can classify every such window in real time. S3 PSRAM was faster than dual-core flash-backed inference (~238 vs ~577 ms for model-only inference measured before PCM support). The quantized weight package is ~1 MB (INT8 plus scales, fused biases, and alignment padding). Both images use QIO flash at 80 MHz.

### Run from a USB host

```bash
# Install pyserial in your Python environment and select your board's serial path.
P=/dev/serial/by-id/YOUR_BOARD_PORT
python verify.py --pcm --chip s3-hal "$P"  # use c3-rtic for C3
# Classify full 128 ms windows from a 16 kHz, mono, signed 16-bit WAV
python classify_wav.py "$P" input.wav
```

The request is `CRNP` followed by 4096 bytes of little-endian PCM; `CRNN` followed by 128 quantized features skips the FFT. On the S3, `CRNF` plus features forces reads directly from flash. Send one request and wait for one response before sending another. Response fields are `CRNN runtime param_count class logit0 logit1 logit2 elapsed_us`, newline-terminated. Logits are scaled by 1000, not probabilities.

## Build and restore

- `python train.py`: train on generated chirps and noise, export weights and the independent NumPy test vectors. Requires NumPy and PyTorch. The recorded training had 192/192 correct on the held-out synthetic set.
- `cargo test -p tinyml-crnn --release`: verify the FFT and logits against the exported fixtures.
- `./build-firmware.sh c3` / `./build-firmware.sh s3` produce `c3.bin` and `s3.bin`. Tested with Espressif Rust 1.100.0.0 (with `rust-src`), Xtensa GCC `esp-16.2.0_20261109`, and espflash 4.7.0. Install the Rust toolchain with [espup](https://github.com/esp-rs/espup), source its environment script, and install `espflash`, or use the local tool directories supported by `build-firmware.sh`. Flash images at offset `0` with esptool and the matching `/dev/serial/by-id` port.
- The C3 uses a vendored RTIC 2.4.0 backend adapted to the ESP32-C3 PAC 0.30 register accessor names. This matches the ESP HAL release candidate with the old RISC-V interrupt-vector hooks required by this RTIC backend. S3 uses the HAL directly; RTIC does not provide an Xtensa backend.
- Before flashing a board with existing firmware, use `esptool read-flash 0 ALL` to save a separate local backup. To restore, verify the backup and write it at offset `0` to the same chip.

## DASS-Medium (workstation only)

The original AudioSet DASS-Medium checkpoint (not included in this repository) at `dass/checkpoint/` has **48,648,239 parameters** and produces 527 class scores. It ran on the workstation CPU in ~1.05 seconds on a synthetic 10-second noise clip (top labels: Static, White noise). The full model was **not** flashed to either ESP32. Even INT8 weights alone would take ~48.6 MB, or ~24.3 MB packed at four bits, before activations; neither board has enough onboard storage or working memory for this deployment. The S3 has 8 MB flash and 8 MB PSRAM; the C3 has 4 MB flash. An external host or a much smaller student model is needed for AudioSet-style tagging.

```bash
# Set up a local CPU environment with PyTorch, Transformers 4.57.6, safetensors and Triton.
hf download saurabhati/DASS_medium_AudioSet_50.2 --local-dir dass/checkpoint
python dass_host.py [16k-mono-input.wav]
```

The host environment uses the workstation's PyTorch and a local venv with Transformers 4.57.6 and safetensors. The checkpoint is `saurabhati/DASS_medium_AudioSet_50.2` from Hugging Face, loaded directly from safetensors with strict key matching. The inference script does not use a remote service.
