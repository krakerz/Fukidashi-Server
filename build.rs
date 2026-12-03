//! Build steps: `$ORIGIN` rpath for `libwebgpu_dawn`, Windows exe icon.

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    let linux = std::env::var("CARGO_CFG_TARGET_OS").is_ok_and(|os| os == "linux");
    let webgpu = std::env::var_os("CARGO_FEATURE_WEBGPU").is_some();
    if linux && webgpu {
        // Applies to the binary, the examples and the integration tests.
        println!("cargo:rustc-link-arg=-Wl,-rpath,$ORIGIN");
    }
    if std::env::var("CARGO_CFG_TARGET_OS").is_ok_and(|os| os == "windows") {
        println!("cargo:rerun-if-changed=assets/icon.ico");
        let mut res = winresource::WindowsResource::new();
        res.set_icon("assets/icon.ico");
        res.compile().expect("embedding the Windows exe icon");
    }
}
