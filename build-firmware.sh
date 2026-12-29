#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export PATH="$PWD/tools/xtensa/bin:$PWD/tools/xtensa-esp-elf/bin:$PATH"
profile=${1:?select c3, s3, or s3-vision}
bin=firmware
case "$profile" in
  c3) chip=c3; target=riscv32imc-unknown-none-elf; feature=c3; size=4 ;;
  s3|s3-vision|s3-vision-vendor|s3-vision-cache64|s3-vision-cacheline64|s3-vision-polygeist|s3-vision-rust-mlir|s3-vision-fast32|s3-vision-fast48|s3-vision-fast64) chip=s3; target=xtensa-esp32s3-none-elf; feature=s3-psram; size=8
      if [[ $profile == s3-vision* ]]; then feature=vision; bin=vision-firmware; fi
      if [[ $profile == s3-vision-vendor ]]; then feature=vision-vendor; fi
      if [[ $profile == s3-vision-cache64 ]]; then feature=vision-vendor,vision-cache64; fi
      if [[ $profile == s3-vision-cacheline64 ]]; then feature=vision-vendor,vision-cacheline64; fi
      if [[ $profile == s3-vision-polygeist ]]; then feature=vision-polygeist; fi
      if [[ $profile == s3-vision-rust-mlir ]]; then feature=vision-rust-mlir; fi
      if [[ $profile == s3-vision-fast* ]]; then feature="vision-vendor,vision-cacheline64,tinyml-mcunet/input${profile#s3-vision-fast}"; fi
      export ESP_HAL_CONFIG_PSRAM_MODE=octal
      export CARGO_PROFILE_RELEASE_LTO=off
      export CARGO_TARGET_XTENSA_ESP32S3_NONE_ELF_RUSTFLAGS='-C link-arg=-nostartfiles' ;;
  *) printf 'Use c3, s3, or s3-vision\n' >&2; exit 2 ;;
esac
export CARGO_TARGET_DIR="$PWD/target/$chip"
cargo_cmd=(cargo)
if [[ ! -x tools/xtensa/bin/cargo ]] && command -v rustup >/dev/null && rustup run esp rustc --version >/dev/null 2>&1; then
  cargo_cmd=(rustup run esp cargo)
fi
espflash=${ESPFLASH:-espflash}
if [[ -x tools/espflash ]]; then espflash=${ESPFLASH:-tools/espflash}; fi
"${cargo_cmd[@]}" build --locked --release --no-default-features --features "$feature" --target "$target" --bin "$bin" -Zbuild-std=core
"$espflash" save-image --chip "esp32$chip" --flash-size "${size}mb" --flash-mode qio --flash-freq 80mhz \
  --merge --skip-padding "$CARGO_TARGET_DIR/$target/release/$bin" "$profile.bin"
