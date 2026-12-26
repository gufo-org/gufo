//! `gufo-completions DIR` writes the completions of `gufo` for bash, zsh and
//! fish to `DIR`, under the names those shells look for. A build tool; it is
//! not installed.

use clap_complete::{Shell, generate_to};

fn main() -> std::io::Result<()> {
    let directory = std::env::args_os().nth(1).ok_or_else(|| {
        std::io::Error::new(std::io::ErrorKind::InvalidInput, "usage: gufo-completions DIR")
    })?;
    std::fs::create_dir_all(&directory)?;
    for shell in [Shell::Bash, Shell::Zsh, Shell::Fish] {
        generate_to(shell, &mut gufo_cli::command_tree(), "gufo", &directory)?;
    }
    Ok(())
}
