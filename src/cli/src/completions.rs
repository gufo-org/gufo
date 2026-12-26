//! Every command line of `gufo` as one clap command, for the shell completions
//! the build writes (`src/bin/gufo_completions.rs`). No command of `gufo` uses
//! it. The options extensions declare are known only at run time and are left
//! out.

use clap::builder::Resettable;
use clap::{Arg, ArgAction, Command};

use crate::options::command::command;
use crate::text::prompt::{self, TextCommand};
use crate::{bench, decide, diagnose, help, serve, speak, transcribe, video};

/// `gufo` with its commands and their options.
pub fn command_tree() -> Command {
    help::COMMANDS.iter().fold(help::command(b"gufo"), |tree, &(name, about)| {
        tree.mut_subcommand(name, |_| {
            match name {
                // As subcommands: fish is given no values of a positional argument.
                "help" => Command::new(name).subcommands(
                    help::COMMANDS
                        .iter()
                        .filter(|&&(topic, _)| topic != "help")
                        .map(|&(topic, about)| Command::new(topic).about(about)),
                ),
                _ => placed(of(name), name),
            }
            .about(about)
        })
    })
}

/// The command line that reads the arguments after `name`.
fn of(name: &str) -> Command {
    match name {
        "serve" => serve::command(),
        "prompt" => prompt::command(TextCommand::Prompt, &[]),
        "chat" => prompt::command(TextCommand::Chat, &[]),
        "bench" => bench::command(&[]),
        "eval" => gufo_eval::command(),
        "video" => command::<video::Request>(&[]),
        "transcribe" => command::<transcribe::Request>(&[]),
        "speak" => command::<speak::Request>(&[]),
        "decide" => command::<decide::Request>(&[]),
        "diagnose" => command::<diagnose::Request>(&[]),
        "extension" => gufo_extension_manager::extension_command(),
        "model" => gufo_extension_manager::model_command(),
        _ => unreachable!("no command line for {name}"),
    }
}

/// `command` as the subcommand `name`: each command is otherwise read on its
/// own, without a program name.
fn placed(command: Command, name: &'static str) -> Command {
    let command = command
        .name(name)
        .bin_name(Resettable::Reset)
        .no_binary_name(false)
        .disable_help_subcommand(true)
        .mut_subcommands(|sub| with_help(sub.bin_name(Resettable::Reset).no_binary_name(false)));
    with_help(command)
}

/// `command` with the `--help` that clap adds itself when it is not read below
/// a command that turns this off, as `gufo` does.
fn with_help(command: Command) -> Command {
    if command.get_arguments().any(|arg| arg.get_id() == "help") {
        return command;
    }
    command.arg(Arg::new("help").short('h').long("help").action(ArgAction::Help).help("Print help"))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn find<'a>(tree: &'a Command, path: &[&str]) -> &'a Command {
        path.iter().fold(tree, |at, name| at.find_subcommand(name).unwrap())
    }

    fn takes(command: &Command, long: &str) -> bool {
        command.get_arguments().any(|arg| arg.get_long() == Some(long))
    }

    #[test]
    fn the_tree_holds_every_command_with_its_options() {
        let mut tree = command_tree();
        // clap checks the whole tree here.
        tree.build();
        let names: Vec<_> = tree.get_subcommands().map(Command::get_name).collect();
        assert_eq!(names, help::COMMANDS.iter().map(|&(name, _)| name).collect::<Vec<_>>());
        for (path, long) in [
            (&["serve"][..], "model"),
            (&["serve"], "port"),
            (&["serve", "llm"], "model"),
            (&["serve", "image"], "port"),
            (&["chat"], "model"),
            (&["bench"], "model"),
            (&["eval"], "base-url"),
            (&["video"], "model"),
            (&["model", "install"], "component"),
            (&["model", "install"], "help"),
            (&["serve", "image"], "help"),
            (&["extension", "list"], "json"),
        ] {
            assert!(takes(find(&tree, path), long), "{path:?} --{long}");
        }
        for name in names.iter().filter(|&&name| name != "help") {
            assert!(takes(find(&tree, &[name]), "help"), "{name}");
        }
    }
}
