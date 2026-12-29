fn main() {
    if std::env::var_os("CARGO_FEATURE_FIRMWARE").is_some() {
        println!("cargo::rustc-link-arg-bin=firmware=-Tlinkall.x");
    }
    if std::env::var_os("CARGO_FEATURE_VISION").is_some() {
        println!("cargo::rustc-link-arg-bin=vision-firmware=-Tlinkall.x");
    }
}
