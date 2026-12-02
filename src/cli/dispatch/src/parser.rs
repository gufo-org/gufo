//! The command-line parser of the commands moved from C++: a port of
//! `ArgParser` (src/cli/arg_parser.hpp) with its sequential walk, messages
//! and help layout, so they read and reject arguments and print help as
//! before. Options a provider declares at run time join the same parser.
//!
//! Arguments and values are bytes: messages echo them as given.

/// How an option reads its value, as the C++ `ArgParser::ParseValue`
/// overload or callback the command registered.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Kind {
    /// `AddFlag`: no value; `--name=value` is an error.
    Flag,
    /// `AddValueFlag`: `--name`, with an empty value, or `--name=value`.
    ValueFlag,
    /// A string, path or custom option that accepts any value.
    Bytes,
    /// `std::size_t` or `std::uint64_t`, read with `std::from_chars`.
    Unsigned,
    /// `int`, read with `std::from_chars`.
    Int,
    /// `std::uint32_t`, read with `std::from_chars`.
    Unsigned32,
    /// `std::int64_t`, read with `std::from_chars`.
    Int64,
    /// `AddCustomOption`: any value, checked by the `custom` callback of
    /// `Parser::parse_with`, whose message is the error.
    Custom,
    /// `float`, read with `std::stof` (through the host).
    Float,
    /// A custom `int` option that reports `Invalid integer for <NAME>`
    /// without the value, for empty values too.
    CustomInt,
}

/// The check of `Kind::Custom` options: the option's index, its spelling and
/// the value; the error is the message.
pub(crate) type Custom<'a> = dyn FnMut(usize, &[u8], &[u8]) -> Result<(), Vec<u8>> + 'a;

/// A value the parser read, in argument order.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum Value {
    Flag,
    Bytes(Vec<u8>),
    Unsigned(u64),
    Int(i32),
    Int64(i64),
    Float(f32),
}

struct Spec {
    short: Vec<u8>,
    long: Vec<u8>,
    hint: Vec<u8>,
    description: Vec<u8>,
    group: Vec<u8>,
    kind: Kind,
}

/// What a successful parse found.
#[derive(Debug, Default)]
pub(crate) struct Parsed {
    /// `-h` or `--help` came before any error; later arguments were not read.
    pub help: bool,
    /// The option values in argument order: the option's index and value.
    pub values: Vec<(usize, Value)>,
    /// The positional arguments.
    pub positionals: Vec<Vec<u8>>,
    /// For each positional, how many option values came before it.
    pub positional_marks: Vec<usize>,
}

impl Parsed {
    /// The last value of option `index`, as the C++ target kept it.
    pub fn last(&self, index: usize) -> Option<&Value> {
        self.values.iter().rev().find(|(option, _)| *option == index).map(|(_, value)| value)
    }

    pub fn bytes(&self, index: usize) -> Option<Vec<u8>> {
        match self.last(index) {
            Some(Value::Bytes(bytes)) => Some(bytes.clone()),
            _ => None,
        }
    }

    pub fn unsigned(&self, index: usize) -> Option<u64> {
        match self.last(index) {
            Some(&Value::Unsigned(value)) => Some(value),
            _ => None,
        }
    }

    pub fn int(&self, index: usize) -> Option<i32> {
        match self.last(index) {
            Some(&Value::Int(value)) => Some(value),
            _ => None,
        }
    }

    pub fn int64(&self, index: usize) -> Option<i64> {
        match self.last(index) {
            Some(&Value::Int64(value)) => Some(value),
            _ => None,
        }
    }

    pub fn float(&self, index: usize) -> Option<f32> {
        match self.last(index) {
            Some(&Value::Float(value)) => Some(value),
            _ => None,
        }
    }

    pub fn flag(&self, index: usize) -> bool {
        self.values.iter().any(|(option, _)| *option == index)
    }

    /// `JoinPositionals`: the positionals joined with spaces, where an empty
    /// result so far takes the next one without a space.
    pub fn joined_positionals(&self) -> Vec<u8> {
        let mut joined = Vec::new();
        for positional in &self.positionals {
            join(&mut joined, positional);
        }
        joined
    }

    /// `JoinPositionals` into the target of option `index`, a string option:
    /// in argument order, the option sets the text and each positional is
    /// joined to it.
    pub fn joined_into(&self, index: usize) -> Vec<u8> {
        let mut text = Vec::new();
        let mut positionals = self.positionals.iter().zip(&self.positional_marks).peekable();
        for (position, (option, value)) in self.values.iter().enumerate() {
            while let Some((positional, _)) = positionals.next_if(|(_, mark)| **mark <= position) {
                join(&mut text, positional);
            }
            if *option == index
                && let Value::Bytes(value) = value
            {
                text.clone_from(value);
            }
        }
        for (positional, _) in positionals {
            join(&mut text, positional);
        }
        text
    }
}

fn join(text: &mut Vec<u8>, positional: &[u8]) {
    if !text.is_empty() {
        text.push(b' ');
    }
    text.extend_from_slice(positional);
}

/// One command's options and help.
pub(crate) struct Parser {
    program: Vec<u8>,
    description: Vec<u8>,
    options: Vec<Spec>,
    positionals: bool,
}

fn concat(parts: &[&[u8]]) -> Vec<u8> {
    parts.concat()
}

/// `std::from_chars` into an unsigned 64-bit integer: digits only.
pub(crate) fn unsigned(text: &[u8]) -> Option<u64> {
    if text.is_empty() || !text.iter().all(u8::is_ascii_digit) {
        return None;
    }
    text.iter()
        .try_fold(0u64, |value, &digit| value.checked_mul(10)?.checked_add(u64::from(digit - b'0')))
}

/// `std::from_chars` into an `int`: an optional `-`, then digits.
fn int(text: &[u8]) -> Option<i32> {
    i32::try_from(int64(text)?).ok()
}

/// `std::from_chars` into an `std::int64_t`: an optional `-`, then digits.
pub(crate) fn int64(text: &[u8]) -> Option<i64> {
    let (negative, digits) = match text.split_first() {
        Some((b'-', digits)) => (true, digits),
        _ => (false, text),
    };
    let magnitude = i128::from(unsigned(digits)?);
    i64::try_from(if negative { -magnitude } else { magnitude }).ok()
}

impl Parser {
    pub fn new(program: &[u8], description: &[u8]) -> Self {
        Self {
            program: program.to_vec(),
            description: description.to_vec(),
            options: Vec::new(),
            positionals: false,
        }
    }

    /// Registers an option and returns its index in `Parsed::values`.
    pub fn add(
        &mut self,
        short: &[u8],
        long: &[u8],
        hint: &[u8],
        description: &[u8],
        group: &[u8],
        kind: Kind,
    ) -> usize {
        self.options.push(Spec {
            short: short.to_vec(),
            long: long.to_vec(),
            hint: hint.to_vec(),
            description: description.to_vec(),
            group: group.to_vec(),
            kind,
        });
        self.options.len() - 1
    }

    /// Accepts positional arguments (`CollectPositionals`,
    /// `JoinPositionals`); without it they are errors.
    pub fn positionals(&mut self) {
        self.positionals = true;
    }

    /// Whether option `index` takes no value (`AddFlag`, `AddValueFlag`).
    pub fn is_flag(&self, index: usize) -> bool {
        matches!(self.options[index].kind, Kind::Flag | Kind::ValueFlag)
    }

    /// `FindOption`: the first option whose short or long name is `name`.
    pub fn find(&self, name: &[u8]) -> Option<usize> {
        self.options.iter().position(|option| {
            (!option.short.is_empty() && name == option.short)
                || (!option.long.is_empty() && name == option.long)
        })
    }

    /// Reads `value` for option `index`, spelled `name` on the command line.
    fn value(
        &self,
        index: usize,
        name: &[u8],
        value: &[u8],
        float: &dyn Fn(&[u8]) -> Option<f32>,
        custom: &mut Custom<'_>,
    ) -> Result<Value, Vec<u8>> {
        let invalid = || concat(&[b"Invalid integer for ", name, b": ", value]);
        match self.options[index].kind {
            Kind::Flag => Ok(Value::Flag),
            Kind::ValueFlag | Kind::Bytes => Ok(Value::Bytes(value.to_vec())),
            Kind::Custom => {
                custom(index, name, value)?;
                Ok(Value::Bytes(value.to_vec()))
            }
            Kind::Unsigned | Kind::Unsigned32 | Kind::Int | Kind::Int64 if value.is_empty() => {
                Err(concat(&[b"Empty value for ", name]))
            }
            Kind::Unsigned => unsigned(value).map(Value::Unsigned).ok_or_else(invalid),
            Kind::Unsigned32 => unsigned(value)
                .filter(|&number| u32::try_from(number).is_ok())
                .map(Value::Unsigned)
                .ok_or_else(invalid),
            Kind::Int => int(value).map(Value::Int).ok_or_else(invalid),
            Kind::Int64 => int64(value).map(Value::Int64).ok_or_else(invalid),
            Kind::CustomInt => {
                int(value).map(Value::Int).ok_or_else(|| concat(&[b"Invalid integer for ", name]))
            }
            Kind::Float => float(value)
                .map(Value::Float)
                .ok_or_else(|| concat(&[b"Invalid float for ", name, b": ", value])),
        }
    }

    /// `Parse`: walks `args` in order and stops at the first error, or at
    /// help. `float` reads a `float` as `std::stof` does.
    pub fn parse(
        &self,
        args: &[&[u8]],
        float: &dyn Fn(&[u8]) -> Option<f32>,
    ) -> Result<Parsed, Vec<u8>> {
        self.parse_with(args, float, &mut |_, _, _| Ok(()))
    }

    /// `parse` with the callbacks of `Kind::Custom` options: `custom` gets
    /// the option's index, its spelling and the value, in argument order.
    pub fn parse_with(
        &self,
        args: &[&[u8]],
        float: &dyn Fn(&[u8]) -> Option<f32>,
        custom: &mut Custom<'_>,
    ) -> Result<Parsed, Vec<u8>> {
        let mut parsed = Parsed::default();
        let mut i = 0;
        while i < args.len() {
            let arg = args[i];
            if arg == b"-h" || arg == b"--help" {
                parsed.help = true;
                return Ok(parsed);
            }
            // `--name=value` / `-n=value` carry their own value.
            if let Some(equals) = arg.iter().position(|&byte| byte == b'=')
                && equals > 0
                && arg[0] == b'-'
            {
                let (name, value) = (&arg[..equals], &arg[equals + 1..]);
                if let Some(index) = self.find(name) {
                    let kind = self.options[index].kind;
                    if kind == Kind::Flag {
                        return Err(concat(&[b"Option ", name, b" does not take a value"]));
                    }
                    let value = self.value(index, name, value, float, custom)?;
                    parsed.values.push((index, value));
                    i += 1;
                    continue;
                }
            }
            if let Some(index) = self.find(arg) {
                let value = match self.options[index].kind {
                    Kind::Flag => Value::Flag,
                    Kind::ValueFlag => Value::Bytes(Vec::new()),
                    _ => {
                        let Some(&value) = args.get(i + 1) else {
                            return Err(concat(&[b"Missing argument for ", arg]));
                        };
                        i += 1;
                        self.value(index, arg, value, float, custom)?
                    }
                };
                parsed.values.push((index, value));
            } else if arg.len() > 1 && arg[0] == b'-' {
                return Err(concat(&[b"Unknown option: ", arg]));
            } else if self.positionals {
                parsed.positional_marks.push(parsed.values.len());
                parsed.positionals.push(arg.to_vec());
            } else {
                return Err(concat(&[b"Unexpected argument: ", arg]));
            }
            i += 1;
        }
        Ok(parsed)
    }

    /// `FormatHelp`: options grouped in registration order, `General` last
    /// with the implicit `-h, --help`.
    pub fn help(&self) -> Vec<u8> {
        let mut out = concat(&[b"Usage: ", &self.program, b" [OPTIONS]"]);
        if self.positionals {
            out.extend_from_slice(b" [ARGS...]");
        }
        out.extend_from_slice(b"\n\n");
        if !self.description.is_empty() {
            out.extend_from_slice(&self.description);
            out.extend_from_slice(b"\n\n");
        }
        let group = |option: &Spec| -> Vec<u8> {
            if option.group.is_empty() { b"Options".to_vec() } else { option.group.clone() }
        };
        let mut order: Vec<Vec<u8>> = Vec::new();
        for option in &self.options {
            let name = group(option);
            if !order.contains(&name) {
                order.push(name);
            }
        }
        let general = order.iter().position(|name| name == b"General");
        if let Some(position) = general {
            let name = order.remove(position);
            order.push(name);
        }
        for name in &order {
            out.extend_from_slice(name);
            out.extend_from_slice(b":\n");
            for option in self.options.iter().filter(|option| group(option) == *name) {
                let mut flag = b"  ".to_vec();
                if option.short.is_empty() {
                    flag.extend_from_slice(b"    ");
                } else {
                    flag.extend_from_slice(&option.short);
                    if !option.long.is_empty() {
                        flag.extend_from_slice(b", ");
                    }
                }
                flag.extend_from_slice(&option.long);
                if !option.hint.is_empty() {
                    flag.extend_from_slice(&concat(&[b" <", &option.hint, b">"]));
                }
                write_column(&mut out, &flag);
                out.extend_from_slice(&option.description);
                out.push(b'\n');
            }
            if !(general.is_some() && name == b"General") {
                out.push(b'\n');
            }
        }
        if general.is_none() {
            out.extend_from_slice(b"General:\n");
        }
        write_column(&mut out, b"  -h, --help");
        out.extend_from_slice(b"Print help\n");
        out
    }
}

/// `std::left << std::setw(28) << flag << " "`: padded to 28 bytes.
fn write_column(out: &mut Vec<u8>, flag: &[u8]) {
    out.extend_from_slice(flag);
    out.resize(out.len() + 28usize.saturating_sub(flag.len()), b' ');
    out.push(b' ');
}

#[cfg(test)]
#[path = "parser_tests.rs"]
mod tests;
