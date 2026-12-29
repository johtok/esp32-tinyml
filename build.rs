fn main() {
    if std::env::var_os("CARGO_FEATURE_FIRMWARE").is_some() {
        println!("cargo::rustc-link-arg-bin=firmware=-Tlinkall.x");
    }
    if std::env::var_os("CARGO_FEATURE_VISION").is_some() {
        println!("cargo::rustc-link-arg-bin=vision-firmware=-Tlinkall.x");
    }
    if std::env::var_os("CARGO_FEATURE_VISION_VENDOR").is_some() {
        build_vendor();
    }
    if std::env::var_os("CARGO_FEATURE_VISION_POLYGEIST").is_some() {
        let out = std::env::var("OUT_DIR").unwrap();
        let mut compiler = std::process::Command::new("bash");
        compiler.args(["experiments/polygeist/emit.sh", &out]);
        if std::env::var_os("CARGO_FEATURE_VISION_RUST_MLIR").is_some() {
            compiler.arg("--rust-mlir");
        }
        let ok = compiler
            .status()
            .expect("run Polygeist experiment compiler")
            .success();
        assert!(ok, "Polygeist experiment build failed");
        for path in [
            "experiments/polygeist/emit.sh",
            "experiments/polygeist/emit-rust-mlir.sh",
            "experiments/polygeist/generate.py",
            "crates/mcunet-inference/src/graph.rs",
        ] {
            println!("cargo::rerun-if-changed={path}");
        }
        println!("cargo::rerun-if-env-changed=CGEIST");
        println!("cargo::rerun-if-env-changed=ESP_CLANG");
        println!("cargo::rerun-if-env-changed=MLIR_BIN");
        println!("cargo::rustc-link-search=native={out}");
        println!("cargo::rustc-link-lib=static=vision_polygeist");
    }
}

fn build_vendor() {
    use std::{
        env, fs,
        path::{Path, PathBuf},
        process::Command,
    };
    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    let vendor =
        PathBuf::from(env::var_os("ESP_NN_SOURCE").unwrap_or_else(|| "tools/esp-nn".into()));
    let cc = "xtensa-esp32s3-elf-gcc";
    let archiver = "xtensa-esp32s3-elf-ar";
    let files = [
        PathBuf::from("src/vendor_nn.c"),
        vendor.join("src/convolution/esp_nn_conv_s8_mult8_1x1_esp32s3.S"),
        vendor.join("src/convolution/esp_nn_depthwise_conv_s8_kxk_esp32s3.c"),
        vendor.join("src/common/esp_nn_multicore.c"),
    ];
    fs::write(
        out.join("sdkconfig.h"),
        "/* Bare-metal benchmark: no ESP-IDF or FreeRTOS. */\n",
    )
    .unwrap();
    let mut objects = Vec::new();
    for (i, file) in files.iter().enumerate() {
        let obj = out.join(format!("vendor{i}.o"));
        let mut cmd = Command::new(cc);
        cmd.args([
            "-O3",
            "-DNDEBUG",
            "-mlongcalls",
            "-ffunction-sections",
            "-fdata-sections",
            "-c",
        ]);
        for include in [
            &out,
            &vendor.join("include"),
            &vendor.join("src/common"),
            &vendor.join("src/convolution"),
        ] {
            cmd.arg("-I").arg(include);
        }
        assert!(
            cmd.arg(file)
                .arg("-o")
                .arg(&obj)
                .status()
                .unwrap()
                .success(),
            "{}",
            file.display()
        );
        objects.push(obj);
        println!("cargo::rerun-if-changed={}", file.display());
    }
    assert!(Command::new(archiver)
        .arg("crs")
        .arg(out.join("libvision_vendor.a"))
        .args(objects)
        .status()
        .unwrap()
        .success());
    println!("cargo::rerun-if-env-changed=ESP_NN_SOURCE");
    println!(
        "cargo::rerun-if-changed={}",
        Path::new(&vendor).join("include").display()
    );
    println!("cargo::rustc-link-search=native={}", out.display());
    println!("cargo::rustc-link-lib=static=vision_vendor");
}
