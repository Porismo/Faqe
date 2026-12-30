#![forbid(unsafe_code)]
//! Thin launcher for `faqe mcp` so shipping both executables does not duplicate the crate.
use std::path::PathBuf;
use std::process::Command;

fn binary() -> PathBuf {
    if let Ok(exe) = std::env::current_exe() {
        let name = format!("faqe{}", std::env::consts::EXE_SUFFIX);
        let sibling = exe.with_file_name(name);
        if sibling.is_file() {
            return sibling;
        }
    }
    PathBuf::from("faqe")
}

fn main() {
    let mut cmd = Command::new(binary());
    cmd.arg("mcp").args(std::env::args_os().skip(1));
    #[cfg(unix)]
    let err = std::os::unix::process::CommandExt::exec(&mut cmd);
    #[cfg(not(unix))]
    let err = match cmd.status() {
        Ok(status) => std::process::exit(status.code().unwrap_or(1)),
        Err(err) => err,
    };
    let msg = err.to_string().replace('\\', "\\\\").replace('"', "\\\"");
    eprintln!("{{\"error\":\"could not launch faqe mcp: {msg}\"}}");
    std::process::exit(2);
}
