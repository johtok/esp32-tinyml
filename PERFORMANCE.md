# What it would take to make inference 10× faster

These are inference targets, not claims. Keep the 1M-parameter minimum and track task quality separately from latency. Measure end-to-end time as well as operator time, give median and p95 on repeated inputs, and report peak **internal** SRAM separately from PSRAM. Synthetic fixtures establish integration parity, not accuracy.

## S3 vision (160×160 MCUNet-in4)

| On-board stage | Profiled baseline | Channel tiling + SIMD-aligned filters |
|---|---:|---:|
| Pointwise convolutions (97.4M MACs) | 3.384 s | 2.117 s |
| Depthwise convolutions (23.0M MACs) | 3.706 s | 2.211 s |
| Initial spatial convolution (5.5M MACs) | 0.664 s | 0.164 s |
| Pad, residual adds, pooling | 0.331 s | 0.331 s |
| Total | 8.085 s | **4.823 s** |

Same 1,721,936 learned coefficients and quantization. Both S3 fixture runs matched all 1,000 LiteRT outputs byte-for-byte. The original published non-instrumented baseline was 8.147 s/image. Timings are device compute only. `vision_usb.py --profile` reads per-operator timings from the updated firmware. The revised packed model has 7,520 extra alignment bytes, not trained parameters.

1. **Benchmark a vendor-kernel backend before writing more assembly.** Compare against ESP-NN or ESP-DL on the same board, input, and model, checking quantization conventions and accuracy explicitly. Espressif reports [~390 ms on a full MobileNetV2 S3 build](https://components.espressif.com/components/espressif/imagenet_cls), but that is a different graph, runtime, and cache configuration. For our exact model, try ESP-NN per-channel integer kernels or an in-house blocked matrix multiplication if the vendor backend does not support a layer or bit-exact rounding.
2. **Reuse data in internal SRAM.** Batch multiple pixels per weight tile for 1×1 convolution rather than invoking a vector dot for each pixel/output pair. For depthwise, keep a rolling tile of source rows and visit neighboring output pixels while the tap weights are hot. Fuse explicit padding into border handling, and reuse residual buffers where lifetimes permit. Add the second core only after obtaining bandwidth and scratch-size measurements: two cores competing for PSRAM might not provide a 2× gain. Goal for the *unchanged* S3 checkpoint: under 0.82 s/image, with exact quantized fixture parity for equivalent kernels.
3. **If quality permits, offer a smaller-input profile.** A re-export/fine-tune for 96×96 or 80×80 can keep the same parameter count and cut spatial positions by roughly 2.8× or 4×. Measure accuracy, especially on small objects. On the C3, trimming to a few rolling rows and reducing early activations matters more than reducing flash size; the current 969 kB arena cannot fit at all. The C3 variant is a separate engineering target, not a feature flag on the existing graph.

## Audio

Targets for a 128 ms window: real time first on both boards, then ~24 ms S3 / ~50 ms C3. Profile FFT, the two recurrent matrix products and the output head separately. Make an allocation-free streaming frontend with precomputed twiddles and fixed-point FFT, and measure the quantization effect. The ~1 MB recurrent weights are walked eight times per decision. To get a large gain, retrain a temporal-convolution + multirate recurrence: let a small fast path run on every frame and update the wide recurrent state two or four times per window. It can still have ≥1M learned parameters, but must be evaluated as a new model, not benchmarked as the same checkpoint. Measure on real task recordings, not only synthetic chirps and noise. A DASS-distilled student is worth testing for useful audio classes.

## Full DASS

Keep it on the host. For the verified 48.65M-parameter checkpoint, ~1.05 s per 10-second input is the CPU baseline. Profile the PyTorch fallback's selective scan and feature extraction, try a fused scan backend on supported host hardware, and validate both score differences and AudioSet mAP. A fast board-host protocol or a local student is a realistic design; putting the full checkpoint in ESP32 memory is not.
