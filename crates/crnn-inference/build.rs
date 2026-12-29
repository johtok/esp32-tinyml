fn main() {
    if std::env::var_os("CARGO_FEATURE_S3").is_some() {
        use std::{path::PathBuf, process::Command};
        let out = PathBuf::from(std::env::var_os("OUT_DIR").unwrap());
        let obj = out.join("dot16.o");
        assert!(Command::new("xtensa-esp32s3-elf-gcc")
            .args(["-c", "src/dot16.S", "-o"])
            .arg(&obj)
            .status()
            .unwrap()
            .success());
        assert!(Command::new("xtensa-esp32s3-elf-ar")
            .arg("crs")
            .arg(out.join("libcrnn_dot.a"))
            .arg(obj)
            .status()
            .unwrap()
            .success());
        println!("cargo::rerun-if-changed=src/dot16.S");
        println!("cargo::rustc-link-search=native={}", out.display());
        println!("cargo::rustc-link-lib=static=crnn_dot");
    }
}
