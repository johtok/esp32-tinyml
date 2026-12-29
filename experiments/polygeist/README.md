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

## Rust → LLVM IR → MLIR round trip

A separate test generates equivalent fixed-shape **Rust** residual kernels from the same graph. `rustc` emits both its Xtensa object and optimized Xtensa LLVM IR. In the round-trip variant, MLIR 23.1.7 imports that IR into its LLVM dialect, runs canonicalization, CSE and SCCP, and re-exports LLVM IR. The direct-IR and round-trip variants use the **same Espressif clang** for code generation. This does not use Polygeist's C frontend to parse Rust and does not recover affine loops from LLVM IR.

| Residual backend, same firmware image | Adds median | Full inference median | USB round trip |
|---|---:|---:|---:|
| Generic Rust | 109.3 ms | 636.70 ms | 789.27 ms |
| Specialized C, direct Clang | 80.8 ms | 609.26 ms | 761.54 ms |
| Specialized Rust, direct `rustc` | **78.4 ms** | **606.54 ms** | 759.14 ms |
| Specialized Rust IR → Espressif LLVM | 79.1 ms | 607.69 ms | 759.97 ms |
| Same Rust IR → MLIR → Espressif LLVM | 79.1 ms | 607.72 ms | 760.09 ms |

All five paths matched all 1,000 LiteRT scores on the same ten stress images. Each Rust kernel set also matched all 655,360 signed-byte operand pairs in the host differential check. The direct-IR and MLIR-round-trip objects had **byte-identical `.text` and `.literal` sections**; the submillisecond wall-clock difference is not an optimization. Direct `rustc` and direct Clang were very close on specialized code. This result is limited to residual addition and these passes, not all possible higher-level MLIR schedules.

```bash
# Local MLIR tool environment; no system install required. Optionally point
# MLIR_BIN at a different directory containing mlir-opt and mlir-translate.
pixi init tools/rust-mlir
pixi add --manifest-path tools/rust-mlir/pixi.toml mlir=23.1.7
./build-firmware.sh s3-vision-rust-mlir
# Flash s3-vision-rust-mlir.bin. Plain MCU4 requests still run the baseline.
for mode in vendor-dual clang-add rustc-add rust-llvm-add rust-mlir-add; do
  python vision_usb.py "$P" --bench "$mode" --fixtures tools/vision-stress
done
```

The `OUT_DIR` also contains the generated Rust, the imported/optimized MLIR and the original/re-exported LLVM IR. The `check_pairs.py --rust-mlir` test expects `rustc-host.so`, `rust_llvm-host.so` and `rust_mlir-host.so` built from the corresponding `residual-*.ll` files. For the host build only, remove string attributes `"target-cpu"=...` and `"target-features"=...` before compiling with `clang -O3 -Wno-override-module -shared -fPIC` so Xtensa attributes do not affect host codegen.

### Unoptimized (`-O0`) Rust IR input

To check whether MLIR helps when `rustc` has not already optimized the IR, the same residual crate is also emitted with `-Copt-level=0 -Cdebug-assertions=no -Coverflow-checks=no` (release semantics, no LLVM optimizations). All three `-O0`-input variants still pass through the same Espressif Clang `-O3` backend.

| Residual backend, same firmware image | Adds median | Full inference median | USB round trip | Object bytes |
|---|---:|---:|---:|---:|
| Specialized Rust, direct `rustc` (`-O3`) | 78.3 ms | 606.49 ms | 759.09 ms | — |
| Specialized Rust IR (`-O3`) → Espressif LLVM | 79.1 ms | 607.72 ms | 760.08 ms | 2,210 |
| `-O0` Rust IR → Espressif LLVM | 79.1 ms | 607.35 ms | 759.59 ms | 2,266 |
| `-O0` Rust IR → MLIR (canonicalize/CSE/SCCP) → Espressif LLVM | 79.1 ms | 607.13 ms | 759.76 ms | 2,266 |
| `-O0` Rust IR → MLIR (inline/SROA/mem2reg + cleanup) → Espressif LLVM | 87.0 ms | 615.22 ms | 767.68 ms | 2,339 |

All five modes matched all 1,000 LiteRT scores on the ten stress images, and each `-O0`-input backend passed the exhaustive 655,360-pair host differential check (`check_pairs.py --rust-o0`). The `-O0` direct-IR and `-O0` MLIR round-trip objects produced **byte-identical `.text` (1,954 B) and `.literal` (312 B) sections**; Espressif LLVM's `-O3` pipeline already recovered the same code without MLIR. Adding MLIR's `--inline --sroa --mem2reg` passes before export **regressed** adds by **+7.9 ms** (and grew the IR from 1,594 to 3,191 MLIR lines).

```bash
for mode in rustc-add rust-llvm-add rust-o0-llvm-add rust-o0-mlir-add rust-o0-promote-add; do
  python vision_usb.py "$P" --bench "$mode" --fixtures tools/vision-stress
done
```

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
