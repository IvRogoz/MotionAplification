fn main() {
    println!("cargo:rerun-if-changed=assets/motion-amp.ico");
    #[cfg(windows)]
    if std::env::var("TARGET").unwrap().ends_with("-windows-msvc") {
        embed_icon();
    }
}

#[cfg(windows)]
fn embed_icon() {
    use std::{env, fs, path::PathBuf, process::Command};

    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    let script = out.join("icon.rc");
    let resource = out.join("icon.res");
    fs::write(&script, "1 ICON \"assets/motion-amp.ico\"\r\n").unwrap();

    let compiler = find_msvc_tools::find_windows_sdk(env::consts::ARCH)
        .and_then(|sdk| {
            sdk.path()
                .map(|dir| dir.join("rc.exe"))
                .find(|path| path.is_file())
        })
        .unwrap_or_else(|| PathBuf::from("rc.exe"));
    let status = Command::new(compiler)
        .args(["/nologo", "/fo"])
        .arg(&resource)
        .arg(&script)
        .status()
        .expect("Compiling the Windows icon requires rc.exe from the Windows SDK");
    assert!(status.success(), "Windows icon compilation failed");
    println!(
        "cargo:rustc-link-arg-bin=motion-amp-gui={}",
        resource.display()
    );
}
