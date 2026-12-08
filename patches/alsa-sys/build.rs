extern crate pkg_config;

use std::process::Command;

fn ensure_alsa_on_ci() {
    if std::env::var_os("CI").is_none() {
        return;
    }
    if std::env::var_os("VTT_RS_SKIP_CI_ALSA_INSTALL").is_some() {
        return;
    }
    if pkg_config::Config::new().statik(false).probe("alsa").is_ok() {
        return;
    }

    eprintln!("ci: installing libasound2-dev for alsa-sys");
    let _ = Command::new("sudo").args(["apt-get", "update"]).status();
    let status = Command::new("sudo")
        .args(["apt-get", "install", "-y", "libasound2-dev"])
        .status();
    match status {
        Ok(s) if s.success() => {}
        Ok(s) => panic!("ci: apt-get install libasound2-dev failed: {s}"),
        Err(err) => panic!("ci: failed to run apt-get: {err}"),
    }
}

fn main() {
    ensure_alsa_on_ci();

    match pkg_config::Config::new().statik(false).probe("alsa") {
        Err(pkg_config::Error::Failure { command, output }) => panic!(
            "Pkg-config failed - usually this is because alsa development headers are not installed.\n\n\
            For Fedora users:\n# dnf install alsa-lib-devel\n\n\
            For Debian/Ubuntu users:\n# apt-get install libasound2-dev\n\n\
            pkg_config details:\n{}\n",
            pkg_config::Error::Failure { command, output }
        ),
        Err(e) => panic!("{}", e),
        Ok(_alsa_library) => {}
    };
}
