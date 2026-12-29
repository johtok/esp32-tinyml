# Polygeist experiment: exact 160×160 MCUNet on the ESP32-S3

This tries [LLVM Polygeist](https://github.com/llvm/Polygeist) as a **C-to-MLIR frontend** for the ten residual-add operators. It is not a Rust compiler or a replacement for the existing ESP-NN Xtensa assembly kernels. Both C variants use the original 160×160 INT8 checkpoint, full resolution, fixed-point quantization, and identical decoder/input protocol. No pruning, requantization, or input downsampling was used.

## Controlled result

All modes were tested in one firmware build on the same S3 at 240 MHz, with the same dual-core ESP-NN convolution path, PSRAM, and 64 KiB data cache / 64-byte lines. Only the residual-add backend changes. Median device times across ten stress inputs:

| Residual backend | Residual time | Full inference | USB round trip |
|---|---:|---:|---:|
| Existing generic Rust | 108.4 ms | 636.22 ms | 788.82 ms |
| Generated fixed-shape C → Espressif Clang | 80.8 ms | **609.17 ms** | 761.50 ms |
| Same C → Polygeist MLIR/LLVM IR → Espressif Clang | 85.5 ms | **614.00 ms** | 766.29 ms |

Every one of the 1,000 output scores matched LiteRT on all ten inputs in all three modes. Each C backend also passed an exhaustive host differential test of all 65,536 signed-byte input pairs for each of the ten fixed residual operators (655,360 comparisons per backend). The Polygeist frontend emitted `affine.for` loops and the resulting Xtensa ELF kernels ran on the S3. Fixed shapes and quantization constants helped, but Polygeist did **not** beat direct Clang on this kernel. This is not a full-network Polygeist lowering.

The archived frontend initially lowered implicit C boolean-to-int conversions as sign extension (`true` became `-1`), producing wrong scores. The portable input C now spells both conversions explicitly as `condition ? 1 : 0`; the exact reference test above is a prerequisite for accepting timings.

## Reproduction

Use the ESP Rust / Xtensa GCC / espflash setup in the main README, including the pinned ESP-NN source. Install or provide `CGEIST` (the Polygeist `cgeist` or old `mlir-clang` executable) and `ESP_CLANG` (Espressif's Xtensa-capable clang driver). The tested `mlir-clang` is the [authors' PPoPP artifact](https://github.com/wsmoses/PolygeistGPU-Docker) at upstream Polygeist commit `4a232df859a79c7ac0442a0a312ca0251c6f9b38`, LLVM 15.0.0git, and the back end is Espressif clang `esp-22.1.4_20260825`. This is not a measurement of current Polygeist main. The artifact executable can be extracted without pulling or running the entire GPU container:

```bash
mkdir -p tools/polygeist-trial/extracted
crane blob docker.io/ivanradanov/polygeistgpu@sha256:1c052ee6546a72085a5070a524a9d69433cbbb5be95bd6ac7b86c005a4c25edc \
  | tar -xz -C tools/polygeist-trial/extracted root/Polygeist/build/bin/mlir-clang
# Unpack the official Espressif clang archive under tools/polygeist-trial/esp-clang,
# or point ESP_CLANG at its bin/clang (and CGEIST at a different Polygeist build).
./build-firmware.sh s3-vision-polygeist
# Flash s3-vision-polygeist.bin to the S3. Plain MCU4 requests still use Rust.
python vision_usb.py "$P" --bench vendor-dual --fixtures tools/vision-stress
python vision_usb.py "$P" --bench clang-add --fixtures tools/vision-stress
python vision_usb.py "$P" --bench polygeist-add --fixtures tools/vision-stress
```

Generate stress fixtures using the official MCUNet checkpoint and `export.py --stress-dir tools/vision-stress` (see `PERFORMANCE.md`). The build's `OUT_DIR` holds `residual.c`, `residual.mlir`, `residual.ll` and both `.o` files. For exhaustive host checks, put host-built libraries in that directory:

```bash
clang -O3 -Wno-override-module -shared -fPIC "$OUT/residual.ll" -o "$OUT/polygeist-host.so"
clang -O3 -shared -fPIC -DPREFIX=clang_ "$OUT/residual.c" -o "$OUT/clang-host.so"
python experiments/polygeist/check_pairs.py "$OUT"
```

The older frontend uses an i386 ILP32 triple for the header-free C program; Espressif clang retargets the emitted IR to the Xtensa S3 windowed ABI. Every integer width in the C kernel is explicit and matched by the comparison build. The generated Rust adapter checks operator index, buffer size, and quant parameters before calling a specialized function.
