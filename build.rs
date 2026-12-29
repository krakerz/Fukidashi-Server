//! Build steps: `$ORIGIN` rpath for `libwebgpu_dawn`, Windows exe icon.

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    let linux = std::env::var("CARGO_CFG_TARGET_OS").is_ok_and(|os| os == "linux");
    let macos = std::env::var("CARGO_CFG_TARGET_OS").is_ok_and(|os| os == "macos");
    let webgpu = std::env::var_os("CARGO_FEATURE_WEBGPU").is_some();
    if linux && webgpu {
        // Applies to the binary, the examples and the integration tests.
        println!("cargo:rustc-link-arg=-Wl,-rpath,$ORIGIN");
    }
    if macos && webgpu {
        println!("cargo:rustc-link-arg=-Wl,-rpath,@executable_path");
        println!("cargo:rustc-link-arg=-Wl,-rpath,@loader_path");
    }
    if std::env::var("CARGO_CFG_TARGET_OS").is_ok_and(|os| os == "windows") {
        println!("cargo:rerun-if-changed=assets/icon.ico");
        let mut res = winresource::WindowsResource::new();
        res.set_icon("assets/icon.ico");
        res.compile().expect("embedding the Windows exe icon");
    }
}
