#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")/../.." && pwd)
cd "$root"
out=${1:?output directory required}
manifest_dir="$out/kernel-crate"
mkdir -p "$manifest_dir"
# This tiny crate is isolated from the firmware workspace. Rebuild only core,
# for the same Xtensa target, and emit the object and its optimized LLVM IR.
cp "$out/residual-kernels.rs" "$manifest_dir/lib.rs"
printf '%s\n' '[workspace]' '[package]' 'name = "residual-kernels"' 'version = "0.0.0"' 'edition = "2021"' \
  '[lib]' 'path = "lib.rs"' '[profile.release]' 'opt-level = 3' 'panic = "abort"' 'codegen-units = 1' >"$manifest_dir/Cargo.toml"
# Do not inherit Cargo's jobserver or target-dir settings from build.rs.
env -u CARGO_MAKEFLAGS -u MAKEFLAGS -u CARGO_ENCODED_RUSTFLAGS CARGO_BUILD_JOBS=2 \
  "${CARGO:-cargo}" rustc --quiet --manifest-path "$manifest_dir/Cargo.toml" --target-dir "$root/tools/rust-mlir/target" \
  --target xtensa-esp32s3-none-elf --release -Zbuild-std=core -- \
  --emit="llvm-ir=$out/residual-rustc.ll,obj=$out/residual-rustc.o"
mlir_bin=${MLIR_BIN:-$root/tools/rust-mlir/.pixi/envs/default/bin}
clang=${ESP_CLANG:-$root/tools/polygeist-trial/esp-clang/bin/clang}
"$mlir_bin/mlir-translate" --import-llvm "$out/residual-rustc.ll" -o "$out/residual-import.mlir"
"$mlir_bin/mlir-opt" --canonicalize --cse --sccp --canonicalize "$out/residual-import.mlir" -o "$out/residual-opt.mlir"
"$mlir_bin/mlir-translate" --mlir-to-llvmir "$out/residual-opt.mlir" -o "$out/residual-reexport.ll"
# Namespace each externally visible kernel; no strength reduction/IR edits
# are included here. Both LLVM files use the identical Espressif backend.
python - "$out" <<'PY'
import re
import sys
from pathlib import Path
out = Path(sys.argv[1])
for src, dst in [('rustc', 'rust_llvm'), ('reexport', 'rust_mlir')]:
    text = (out / f'residual-{src}.ll').read_text()
    text, names = re.subn(r'@rustc_(\d+)\b', lambda m: f'@{dst}_{m[1]}', text)
    assert names == 10, (src, names)
    (out / f'residual-{dst}.ll').write_text(text)
PY
cc=("$clang" --target=xtensa-esp-unknown-elf -mcpu=esp32s3 -ffreestanding -fno-rtti -O3 -Wno-override-module)
"${cc[@]}" -c "$out/residual-rust_llvm.ll" -o "$out/residual-rust_llvm.o"
"${cc[@]}" -c "$out/residual-rust_mlir.ll" -o "$out/residual-rust_mlir.o"
xtensa-esp32s3-elf-ar crs "$out/libvision_polygeist.a" "$out/residual-rustc.o" "$out/residual-rust_llvm.o" "$out/residual-rust_mlir.o"
