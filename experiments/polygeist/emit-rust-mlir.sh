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
build=(env -u CARGO_MAKEFLAGS -u MAKEFLAGS -u CARGO_ENCODED_RUSTFLAGS CARGO_BUILD_JOBS=2
  "${CARGO:-cargo}" rustc --quiet --manifest-path "$manifest_dir/Cargo.toml" --target-dir "$root/tools/rust-mlir/target"
  --target xtensa-esp32s3-none-elf --release -Zbuild-std=core --)
"${build[@]}" --emit="llvm-ir=$out/residual-rustc.ll,obj=$out/residual-rustc.o"
# Disable the LLVM optimization pipeline for the residual crate only. Use
# release semantics (no extra debug/overflow checks), not a debug build.
"${build[@]}" -Copt-level=0 -Cdebug-assertions=no -Coverflow-checks=no \
  --emit="llvm-ir=$out/residual-rustc-o0.ll"
mlir_bin=${MLIR_BIN:-$root/tools/rust-mlir/.pixi/envs/default/bin}
clang=${ESP_CLANG:-$root/tools/polygeist-trial/esp-clang/bin/clang}
"$mlir_bin/mlir-translate" --import-llvm "$out/residual-rustc.ll" -o "$out/residual-import.mlir"
"$mlir_bin/mlir-opt" --canonicalize --cse --sccp --canonicalize "$out/residual-import.mlir" -o "$out/residual-opt.mlir"
"$mlir_bin/mlir-translate" --mlir-to-llvmir "$out/residual-opt.mlir" -o "$out/residual-reexport.ll"
"$mlir_bin/mlir-translate" --import-llvm "$out/residual-rustc-o0.ll" -o "$out/residual-import-o0.mlir"
"$mlir_bin/mlir-opt" --canonicalize --cse --sccp --canonicalize \
  "$out/residual-import-o0.mlir" -o "$out/residual-opt-o0.mlir"
"$mlir_bin/mlir-opt" --inline --sroa --mem2reg --canonicalize --cse --sccp --canonicalize \
  "$out/residual-import-o0.mlir" -o "$out/residual-promote-o0.mlir"
"$mlir_bin/mlir-translate" --mlir-to-llvmir "$out/residual-opt-o0.mlir" -o "$out/residual-reexport-o0.ll"
"$mlir_bin/mlir-translate" --mlir-to-llvmir "$out/residual-promote-o0.mlir" -o "$out/residual-reexport-o0-promote.ll"
# Namespace each externally visible kernel; no strength reduction/IR edits
# are included here. Both LLVM files use the identical Espressif backend.
python - "$out" <<'PY'
import re
import sys
from pathlib import Path
out = Path(sys.argv[1])
for src, dst in [('rustc', 'rust_llvm'), ('reexport', 'rust_mlir'),
                 ('rustc-o0', 'rust_o0_llvm'), ('reexport-o0', 'rust_o0_mlir'),
                 ('reexport-o0-promote', 'rust_o0_promote')]:
    text = (out / f'residual-{src}.ll').read_text()
    text, names = re.subn(r'@rustc_(\d+)\b', lambda m: f'@{dst}_{m[1]}', text)
    assert names == 10, (src, names)
    # O0 can leave compiler-generated Rust helper definitions visible in
    # multiple baseline objects. Rename their definitions and call sites,
    # without changing linkage or touching any external declarations.
    helpers = set(re.findall(r'^define [^\n]*?@(_R\w+)\(', text, re.M))
    text = re.sub(r'@(_R\w+)\b', lambda m: f'@{dst}_helper_{m[1]}' if m[1] in helpers else m[0], text)
    (out / f'residual-{dst}.ll').write_text(text)
PY
cc=("$clang" --target=xtensa-esp-unknown-elf -mcpu=esp32s3 -ffreestanding -fno-rtti -O3 -Wno-override-module)
objects=("$out/residual-rustc.o")
for mode in rust_llvm rust_mlir rust_o0_llvm rust_o0_mlir rust_o0_promote; do
  "${cc[@]}" -c "$out/residual-$mode.ll" -o "$out/residual-$mode.o"
  objects+=("$out/residual-$mode.o")
done
xtensa-esp32s3-elf-ar crs "$out/libvision_polygeist.a" "${objects[@]}"
