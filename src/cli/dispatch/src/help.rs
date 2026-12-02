//! The top-level usage text.

use std::io::{self, Write};

/// Writes the top-level help for `program` to standard output.
pub(crate) fn print_help(program: &[u8]) {
    let mut out = io::stdout().lock();
    let _ = write_help(&mut out, program);
    let _ = out.flush();
}

fn write_help(out: &mut impl Write, program: &[u8]) -> io::Result<()> {
    out.write_all(b"Usage: ")?;
    out.write_all(program)?;
    out.write_all(
        b" <COMMAND> [OPTIONS]\n\n\
Fast LLM & DiT video inference engine for AMD Strix Halo (gfx1151).\n\n\
Commands:\n\
\x20 serve          Start the OpenAI-compatible HTTP server\n\
\x20 prompt         Execute one prompt request and exit\n\
\x20 chat           Start an interactive terminal conversation\n\
\x20 bench          Benchmark prompt processing and token generation\n\
\x20 eval           Evaluate an OpenAI-compatible text server\n\
\x20 video          Generate MiniMax H3 text-to-video\n\
\x20 transcribe     Transcribe WAV audio with a speech recognition model\n\
\x20 speak          Synthesize speech or voice-chat with a speech model\n\
\x20 decide         Answer typed decision questions with a decision model\n\
\x20 diagnose       Inspect system hardware, memory, and drivers\n\
\x20 extension      Install, list, rebuild and remove extension modules\n\
\x20 model          Download, list, update and remove model weights\n\
\x20 help           Print help for a specific command\n\n\
Run '",
    )?;
    out.write_all(program)?;
    out.write_all(b" help <COMMAND>' or '")?;
    out.write_all(program)?;
    out.write_all(
        b" <COMMAND> --help' for details on a command\n\n\
Options:\n\
\x20 -h, --help     Print help\n\
\x20 -v, --version  Print version\n",
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn help_names_the_program() {
        let mut out = Vec::new();
        write_help(&mut out, b"/opt/gufo").unwrap();
        let text = String::from_utf8(out).unwrap();
        assert!(text.starts_with("Usage: /opt/gufo <COMMAND> [OPTIONS]\n\n"));
        assert!(text.contains(
            "Run '/opt/gufo help <COMMAND>' or '/opt/gufo <COMMAND> --help' for details"
        ));
        assert!(text.contains("\n  eval           Evaluate an OpenAI-compatible text server\n"));
        assert!(text.ends_with("  -v, --version  Print version\n"));
    }
}
