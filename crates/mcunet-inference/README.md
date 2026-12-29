# tinyml-mcunet

Heap-free, `no_std` Rust inference for the INT8 ImageNet MCUNet-in4 classifier. The packaged graph contains **1,721,936 learned coefficients** (about 1.73M as listed upstream). It accepts a 160×160 RGB crop and returns 1,000 quantized ImageNet logits (class indices in ImageNet order). The caller supplies the arena; this graph uses 969,408 bytes with the current memory planner.

```rust
use tinyml_mcunet::{input_buffer, model_bytes, run_preloaded, Scalar, ARENA_BYTES};

let mut arena = vec![0i8; ARENA_BYTES]; // embedded callers can use static memory or PSRAM
input_buffer(&mut arena).unwrap().fill(0); // replace with quantized RGB bytes
let scores = run_preloaded::<Scalar>(&mut arena, model_bytes()).unwrap();
assert_eq!(scores.len(), 1000);
```

Convert unsigned RGB bytes with `quantize_rgb`. The model expects a center crop after resizing; the crate does not decode photo formats. Output floats, if needed, are `(logit - OUTPUT_ZERO_POINT) * OUTPUT_SCALE`. Use `Dot` to supply a board-specific INT8 SIMD dot product, or use `Scalar` on any target. The workspace includes S3 firmware that keeps weights and arena in PSRAM and uses SIMD for aligned dot products.

## Model provenance and validation

- MIT HAN Lab [MCUNet model zoo](https://github.com/mit-han-lab/mcunet), `mcunet-in4`.
- [Official INT8 TFLite](https://hanlab18.mit.edu/projects/tinyml/mcunet/release/mcunet-512kb-2mb_imagenet.tflite), SHA-256 `1ad36261efdc5185d5236e7f8306a9481d9044c56cbb72f9230fbc67ba13545e`.
- `python tools/export.py /path/to/official.tflite` regenerates the embedded weights, graph and fixtures (`numpy`, `tflite`, `ai-edge-litert`). The packer folds input zero points into biases and removes no-op pads and the final reshape; it does not retrain the checkpoint.
- The unit test compares every output byte to LiteRT's reference interpreter on two synthetic inputs. Both also matched exactly on the ESP32-S3. This is inference parity, not a new ImageNet accuracy measurement.

Experimental `input32`, `input48`, and `input64` features select smaller input graphs sharing the same packed weights. Select at most one; no feature selects the original 160×160 graph. These resize the final global-average window but do not retrain the checkpoint. They are latency experiments, not accuracy-preserving substitutes (see the repository's `PERFORMANCE.md`). `SIDE` and `INPUT_BYTES` report the configured shape.

The Rust implementation is MIT licensed; the upstream MIT HAN Lab license and attribution are in `LICENSE-MCUNET`.
