//! Ensure ALSA headers exist in CI when the workflow apt step is a no-op.
//!
//! `awalsh128/cache-apt-pkgs-action` can exit successfully without installing
//! packages (apt 404s on some ubuntu-latest images). Cargo then fails in
//! `alsa-sys`. This install only runs under CI on Debian/Ubuntu when `alsa`
//! is missing from pkg-config.

use std::process::Command;

fn main() {
    println!("cargo:rerun-if-env-changed=CI");
    println!("cargo:rerun-if-env-changed=VTT_RS_SKIP_CI_ALSA_INSTALL");

    if std::env::var_os("CI").is_none() {
        return;
    }
    if std::env::var_os("VTT_RS_SKIP_CI_ALSA_INSTALL").is_some() {
        return;
    }
    if !cfg!(target_os = "linux") {
        return;
    }
    if alsa_available() {
        return;
    }

    eprintln!("ci: alsa.pc missing; installing libasound2-dev");
    run_or_warn(&["apt-get", "update"]);
    run_or_warn(&["apt-get", "install", "-y", "libasound2-dev"]);
}

fn alsa_available() -> bool {
    Command::new("pkg-config")
        .args(["--exists", "alsa"])
        .status()
        .map(|status| status.success())
        .unwrap_or(false)
}

fn run_or_warn(args: &[&str]) {
    let mut cmd = Command::new("sudo");
    cmd.args(args);
    match cmd.status() {
        Ok(status) if status.success() => {}
        Ok(status) => eprintln!("ci: sudo {} exited with {status}", args.join(" ")),
        Err(err) => eprintln!("ci: failed to run sudo {}: {err}", args.join(" ")),
    }
}
