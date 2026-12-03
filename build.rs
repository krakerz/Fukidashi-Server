//! Lets a WebGPU build find `libwebgpu_dawn` in the folder of the binary.

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    let linux = std::env::var("CARGO_CFG_TARGET_OS").is_ok_and(|os| os == "linux");
    let webgpu = std::env::var_os("CARGO_FEATURE_WEBGPU").is_some();
    if linux && webgpu {
        // Applies to the binary, the examples and the integration tests.
        println!("cargo:rustc-link-arg=-Wl,-rpath,$ORIGIN");
    }
}
