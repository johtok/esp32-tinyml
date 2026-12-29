#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")/../.." && pwd)
cd "$root"
out=${1:?output directory required}
mkdir -p "$out"
trial=$root/tools/polygeist-trial
cgeist=${CGEIST:-$trial/extracted/root/Polygeist/build/bin/mlir-clang}
clang=${ESP_CLANG:-$trial/esp-clang/bin/clang}
gen=(python experiments/polygeist/generate.py crates/mcunet-inference/src/graph.rs "$out")
if [[ ${2:-} == --rust-mlir ]]; then gen+=(--rust-mlir); fi
"${gen[@]}"
# i386 is the host frontend's ILP32 ABI; this C has no headers, OS dependencies,
# floating point, or target-sized layout assumptions. Retarget the emitted IR.
pg=("$cgeist" "$out/residual.c" --target=i386-unknown-linux-gnu -DPREFIX=polygeist_ '-function=*' --raise-scf-to-affine -S -O3)
"${pg[@]}" -o "$out/residual.mlir"
"${pg[@]}" -emit-llvm -o "$out/residual.ll"
cc=("$clang" --target=xtensa-esp-unknown-elf -mcpu=esp32s3 -ffreestanding -fno-rtti -O3 -ffunction-sections)
"${cc[@]}" -Wno-override-module -c "$out/residual.ll" -o "$out/residual-polygeist.o"
"${cc[@]}" -DPREFIX=clang_ -c "$out/residual.c" -o "$out/residual-clang.o"
rm -f -- "$out/libvision_polygeist.a"
xtensa-esp32s3-elf-ar crs "$out/libvision_polygeist.a" "$out/residual-polygeist.o" "$out/residual-clang.o"
if [[ ${2:-} == --rust-mlir ]]; then
  bash experiments/polygeist/emit-rust-mlir.sh "$out"
fi
