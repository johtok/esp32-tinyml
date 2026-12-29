# What it would take to make inference 10× faster

These are inference targets, not claims. Keep the 1M-parameter minimum and track task quality separately from latency. Measure end-to-end time as well as operator time, give median and p95 on repeated inputs, and report peak **internal** SRAM separately from PSRAM. Synthetic fixtures establish integration parity, not accuracy.

## ESP32-S3 resource audit: 10× target reached for vision

The full 160×160, 1,721,936-parameter INT8 checkpoint now runs in **635.84 ms median** (635.70–636.77 ms over ten distinct stress inputs), **12.8× faster** than the original 8.147 s/image release. All 10,000 output scores matched the LiteRT reference byte-for-byte. Median USB round trip was **788.26 ms**, including the 76,800-byte input transfer. The ordinary `MCU4` path also selects the accelerated backend on a vendor build; it measured 632.64 ms median on the two original fixture images.

| Controlled test | Device time |
|---|---:|
| Scalar, one core (before vendor changes) | 10,098 ms |
| Rust SIMD from PSRAM, one core (before vendor changes) | 4,860 ms |
| Rust SIMD from flash, one core (before vendor changes) | 7,089 ms |
| Final ESP-NN hybrid, one core, 64 KB cache/64 B lines | 878 ms |
| Final ESP-NN hybrid, both cores, 64 KB cache/64 B lines | 636 ms |

- **Clock and work split:** cycle counter measured ~239 MHz (240 MHz nominal). On the final dual run the cores spent about 408 and 405 ms inside convolution respectively; 51 convolutions were split. These durations include memory stalls and are **not** measures of individual SIMD lane occupancy. The second core waits during padding, residual adds, USB and the final one-position classifier head.
- **SIMD:** selected ESP-NN kernels ran 66 pointwise half-jobs, 34 depthwise half-jobs and 2 RGB stem half-jobs per image (51 of 52 complete convolution layers). For each 7×7 depthwise filter our adapter verifies `128 × sum(abs(weights)) ≤ 524287` for each output channel before using its signed 20-bit SIMD accumulator. Arbitrary filters that fail this worst-case partial-sum bound fall back to Rust.
- **Cache and memory:** with identical kernels, 64 B cache lines reduced the 64 KB-cache run from 756 to 636 ms. Streaming the 1.858 MB packed weights into internal RAM reached ~46.6 MB/s from PSRAM vs ~16.4 MB/s from mapped flash; this is a CPU copy benchmark, not a physical bus-bandwidth measurement. The weights and tensor arena use 2,827,632 bytes (34% of verified 8 MiB PSRAM). ELF `.bss` for this build was ~168 KiB, including two internal vendor scratch buffers and the secondary core stack; it does not measure stack high-water usage.
- **Remaining bottlenecks:** pointwise ~218 ms, depthwise ~179 ms, padding ~111 ms, residual adds ~109 ms, RGB stem ~19 ms. Padding and adds alone take ~35% and run serially. Next prioritize tile/fusion or parallel row handling and overlap the USB transfer with processing where the application needs throughput. There is no reason to allocate the remaining PSRAM just to use it.
- **Audio recheck:** S3 244.22 ms including FFT, 238.04 ms on features, 576.82 ms on features from flash. C3 500.68 ms including FFT, 426.02 ms on features. Both still match 12/12 fixtures in PCM mode. The C3's ~75 ms gap makes its software-floating-point frontend the next measurable audio target; the single-core C3 does not have the S3 vector unit. The S3 is left running the fastest vision firmware after this audit.
- **DASS host check:** CPU smoke run reported 0.90 s with 4 threads vs 1.14 s with 1 thread (one observation each; not an accuracy or stable throughput benchmark).

### Reproduce the audit

The vendor source is optional (Apache-2.0) and is linked only for this firmware build; the portable Rust crate remains standalone. Build with the same S3 toolchain as in the repository README:

```bash
git clone https://github.com/espressif/esp-nn tools/esp-nn
git -C tools/esp-nn checkout d365a5495239fff355dbd46b03fce672f9d8ac53
./build-firmware.sh s3-vision-cacheline64
# Flash s3-vision-cacheline64.bin at offset 0 on the S3 only.
python vision_usb.py "$P" --info
python vision_usb.py "$P" --bench vendor --repeat 3
python vision_usb.py "$P" --bench vendor-dual --repeat 3
# After downloading the official checkpoint (see crate README):
python crates/mcunet-inference/tools/export.py in4.tflite --stress-dir tools/vision-stress
python vision_usb.py "$P" --bench vendor-dual --fixtures tools/vision-stress
```

The `s3-vision-vendor` and `s3-vision-cache64` targets are the 32 KB/32 B and 64 KB/32 B cache controls. Hardware values can be confirmed with `--info`. The startup cache experiment is for this bare-metal S3 linker layout; do not copy it into other firmware without checking its RAM layout.

## Polygeist experiment: no input or accuracy tradeoff

At 160×160, using Polygeist for all ten residual adds gave **614.00 ms** per image versus **636.22 ms** with the existing Rust adds. The same specialized C sent directly to Espressif Clang gave **609.17 ms**. All three produced exact LiteRT logits. The fixed-shape specialization helped more than the choice of frontend. A follow-up using fixed-shape Rust measured **606.54 ms** directly from `rustc`, **607.69 ms** when lowering its LLVM IR with Espressif LLVM, and **607.72 ms** after a Rust IR → MLIR → LLVM IR round trip; the last two emitted identical instruction bytes and literals. Testing unoptimized (`-O0`, release semantics) Rust IR into the same Espressif `-O3` backend gave **607.35 ms** direct and **607.13 ms** through MLIR canonicalize/CSE/SCCP (again byte-identical `.text` and `.literal`), while adding MLIR `--inline --sroa --mem2reg` regressed to **615.22 ms** (+7.9 ms in residual adds). See the [experiment, toolchain pins and reproduction](experiments/polygeist/README.md).

## Sub-100 ms experiment: same weights, smaller input

All four builds use the byte-identical **1,721,936-parameter** packed model. The reduced-input graphs resize intermediate tensors and the final global-average window; they **do not** fine-tune or recalibrate the checkpoint.

| RGB input | MACs | S3 inference median | USB round-trip median | Top-1 / top-5 on the same 200 labeled images |
|---|---:|---:|---:|---:|
| 160×160 | 125.9M | 635.8 ms | 788.3 ms | 65.0% / 88.5% |
| 64×64 | 20.4M | 188.0 ms | 213.8 ms | 23.5% / 51.0% |
| 48×48 | 13.4M | 160.5 ms | 175.8 ms | 17.0% / 34.0% |
| 32×32 | 5.34M | 77.3 ms | 84.6 ms | 5.0% / 12.0% |

For each smaller profile, all 1,000 scores matched the **same-resolution** LiteRT model on ten stress cases. The 32×32 numbers use normal requests, repeated three times over ten distinct inputs (30 runs; device range 77.29–77.43 ms). Timings exclude image capture, decoding and resizing. The labeled check is a balanced 20-per-class sample of the 160 px Imagenette validation subset, scored against **all 1,000 head classes**, not a 10-way restricted head. This is not a full ImageNet accuracy estimate. The 32×32 build meets the speed target but is not a useful drop-in replacement; the full-resolution firmware was restored.

```bash
# Build and flash this separate experimental image to test the fast profile.
./build-firmware.sh s3-vision-fast32
python vision_usb.py "$P" --side 32
# Reproduce the labeled quality comparison (in a venv with numpy, tflite,
# ai-edge-litert, pyarrow and Pillow):
hf download ShaomuTan/imagenette --repo-type dataset --revision 346d1085bd523f95af20b2c12b5fcd6b49142579 \
  160px/validation-00000-of-00001.parquet --local-dir tools/imagenette
python crates/mcunet-inference/tools/eval_imagenette.py in4.tflite tools/imagenette/160px/validation-00000-of-00001.parquet
```

A useful sub-100 ms classifier should be trained or distilled at its deployment resolution on the intended classes, then tested on held-out task images. The current uncompressed 160×160 USB transfer alone adds about 150 ms, so even radically faster inference would not make this transport sub-100 ms end to end at full resolution.

## Earlier S3 vision profile (160×160 MCUNet-in4)

| On-board stage | Profiled baseline | Channel tiling + SIMD-aligned filters |
|---|---:|---:|
| Pointwise convolutions (97.4M MACs) | 3.384 s | 2.117 s |
| Depthwise convolutions (23.0M MACs) | 3.706 s | 2.211 s |
| Initial spatial convolution (5.5M MACs) | 0.664 s | 0.164 s |
| Pad, residual adds, pooling | 0.331 s | 0.331 s |
| Total | 8.085 s | **4.823 s** |

Same 1,721,936 learned coefficients and quantization. Both S3 fixture runs matched all 1,000 LiteRT outputs byte-for-byte. The original published non-instrumented baseline was 8.147 s/image. Timings are device compute only. `vision_usb.py --profile` reads per-operator timings from the updated firmware. The revised packed model has 7,520 extra alignment bytes, not trained parameters.

Initial directions tested or still relevant:

1. **Benchmark a vendor-kernel backend before writing more assembly.** Compare against ESP-NN or ESP-DL on the same board, input, and model, checking quantization conventions and accuracy explicitly. Espressif reports [~390 ms on a full MobileNetV2 S3 build](https://components.espressif.com/components/espressif/imagenet_cls), but that is a different graph, runtime, and cache configuration. For our exact model, try ESP-NN per-channel integer kernels or an in-house blocked matrix multiplication if the vendor backend does not support a layer or bit-exact rounding.
2. **Reuse data in internal SRAM.** Batch multiple pixels per weight tile for 1×1 convolution rather than invoking a vector dot for each pixel/output pair. For depthwise, keep a rolling tile of source rows and visit neighboring output pixels while the tap weights are hot. Fuse explicit padding into border handling, and reuse residual buffers where lifetimes permit. Add the second core only after obtaining bandwidth and scratch-size measurements: two cores competing for PSRAM might not provide a 2× gain. This was the route to the original under-0.82 s target; further SRAM tiling and fusion are still open.
3. **If quality permits, offer a smaller-input profile.** A re-export/fine-tune for 96×96 or 80×80 can keep the same parameter count and cut spatial positions by roughly 2.8× or 4×. Measure accuracy, especially on small objects. On the C3, trimming to a few rolling rows and reducing early activations matters more than reducing flash size; the current 969 kB arena cannot fit at all. The C3 variant is a separate engineering target, not a feature flag on the existing graph.

## Audio

Targets for a 128 ms window: real time first on both boards, then ~24 ms S3 / ~50 ms C3. Profile FFT, the two recurrent matrix products and the output head separately. Make an allocation-free streaming frontend with precomputed twiddles and fixed-point FFT, and measure the quantization effect. The ~1 MB recurrent weights are walked eight times per decision. To get a large gain, retrain a temporal-convolution + multirate recurrence: let a small fast path run on every frame and update the wide recurrent state two or four times per window. It can still have ≥1M learned parameters, but must be evaluated as a new model, not benchmarked as the same checkpoint. Measure on real task recordings, not only synthetic chirps and noise. A DASS-distilled student is worth testing for useful audio classes.

## Full DASS

Keep it on the host. For the verified 48.65M-parameter checkpoint, ~1.05 s per 10-second input is the CPU baseline. Profile the PyTorch fallback's selective scan and feature extraction, try a fused scan backend on supported host hardware, and validate both score differences and AudioSet mAP. A fast board-host protocol or a local student is a realistic design; putting the full checkpoint in ESP32 memory is not.
