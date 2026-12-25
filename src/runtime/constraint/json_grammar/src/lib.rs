//! Grammars for JSON answers and tool calls: compiled from JSON Schemas,
//! stepped per token, and turned into masks of a vocabulary.
//! `include/gufo/json_grammar.h` is the C interface.
#![deny(unsafe_code)]
#![deny(clippy::undocumented_unsafe_blocks)]

mod abi;
mod automaton;
mod cache;
mod chars;
mod compiler;
mod decimal;
mod envelope;
mod error;
mod grammar;
mod json;
mod keyword;
mod lexeme;
mod masks;
mod matcher;
mod number;
mod pattern;
mod reasoning;
mod regex;
mod string;
mod syntax;
mod tools;
mod vocabulary;
mod work;

pub use abi::*;

#[cfg(test)]
mod memory_tests;
#[cfg(test)]
mod tests;
