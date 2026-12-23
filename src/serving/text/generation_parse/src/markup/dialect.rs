//! Calls of a registered dialect, read by its scanner and checked against
//! the declared schemas.

use crate::args::json_out::{partial_string, prefix};
use crate::args::schema::{accepts, may_be_string, resolve};
use crate::args::{Argument, Call};
use crate::config::{Error, Host, Markup, ScannedArgument, Tool};
use crate::text::{trim, try_parse_json, utf8};
use gufo_json::Value;

/// The schema root and declared properties of the tool `name`, if any.
fn declared<'a>(tools: &'a [Tool], name: &[u8]) -> Option<(&'a Value, &'a Value)> {
    let schema = tools
        .iter()
        .find(|tool| tool.name.as_bytes() == name)
        .and_then(|tool| tool.schema.as_ref())?;
    match resolve(schema, schema).and_then(|object| object.get("properties")) {
        Some(properties @ Value::Object(_)) => Some((schema, properties)),
        _ => None,
    }
}

/// The declared property an argument names.
fn property<'a>(properties: &'a Value, name: &[u8]) -> Option<&'a Value> {
    std::str::from_utf8(name).ok().and_then(|name| properties.get(name))
}

/// Whether a property's finite values (`const` or `enum`) include `value`;
/// `None` when it lists none.
fn lists(root: &Value, property: &Value, value: &Value) -> Option<bool> {
    let schema = resolve(root, property)?;
    let same = |candidate: &Value| match (candidate, value) {
        (Value::Number(listed), Value::Number(read)) => listed.value() == read.value(),
        _ => candidate == value,
    };
    if let Some(constant) = schema.get("const") {
        return Some(same(constant));
    }
    schema.get("enum").and_then(Value::as_array).map(|values| values.iter().any(same))
}

/// The argument prefix the advertised schema accepts. A `string="false"`
/// value that fails its declared type rejects the call, as for Qwen.
/// Streaming keeps only the arguments before that rejection. A
/// `string="true"` value whose `const`/`enum` lists its JSON reading but not
/// the string takes that JSON type: asked for 17 under `enum: ["42", 17]`,
/// DeepSeek may still flag it a string (#1715). Other strings and unknown
/// parameters stay as the dialect wrote them, so `null` under a nullable
/// string stays `"null"`, as in llama.cpp.
///
/// With `untyped`, the dialect's tags carry no type marker (MiniMax writes
/// `<days>3</days>`), so its scanner only guesses and a declared property's
/// schema decides, as llama.cpp's MiniMax-M3 parser (common/parsers/
/// minimax-m3.cpp at 1579b025) does (#2177): a schema that may be a string
/// reads the text, so a `.json` file's content under `content: string`
/// stays text; any other reads the JSON value it accepts, so `3` under
/// `days: integer` is 3. A value llama.cpp would not parse keeps a string
/// guess and rejects a JSON one.
///
/// With `unenforced`, no grammar held the values to the schema, so one that
/// fits no declared type is kept as written instead of rejecting the call.
/// Text that is no JSON value then becomes a string (`arguments_json`).
/// An untyped `null` under a nullable string is then null, as Loom's own reader
/// (tool_xml.c) and the Qwen parser read it.
fn read_arguments(
    tools: &[Tool],
    name: &[u8],
    arguments: &[ScannedArgument],
    untyped: bool,
    unenforced: bool,
) -> Result<Vec<Argument>, Error> {
    let schema = declared(tools, name);
    let mut converted = Vec::new();
    converted.try_reserve(arguments.len())?;
    for argument in arguments {
        let mut is_string = argument.is_string;
        let mut value = argument.value.as_slice();
        if let Some((root, properties)) = schema
            && let Some(property) = property(properties, &argument.name)
        {
            if untyped {
                let null = unenforced
                    && !is_string
                    && trim(value) == b"null"
                    && accepts(root, property, &Value::Null)?;
                if may_be_string(root, property) && !null {
                    is_string = true;
                } else {
                    match try_parse_json(trim(value))? {
                        Some(parsed) if accepts(root, property, &parsed)? => {
                            is_string = false;
                            value = trim(value);
                        }
                        _ if is_string || unenforced => {}
                        _ => return Ok(converted),
                    }
                }
            } else if !is_string {
                match try_parse_json(trim(value))? {
                    Some(parsed) if accepts(root, property, &parsed)? => {}
                    _ if unenforced => {}
                    _ => return Ok(converted),
                }
            } else if let Some(parsed) = try_parse_json(trim(value))?
                && !matches!(parsed, Value::String(_))
                && lists(root, property, &parsed) == Some(true)
                && lists(root, property, &Value::String(utf8(value)?)) == Some(false)
            {
                is_string = false;
                value = trim(value);
            }
        }
        converted.push(Argument { name: utf8(&argument.name)?, value: utf8(value)?, is_string });
    }
    Ok(converted)
}

/// An unfinished string streams unless its `const`/`enum` lists a JSON value
/// that may replace it once complete. With `untyped`, a declared property
/// streams only a string the scanner reports while its schema may be a
/// string, the only reading that keeps the text.
fn streams_unfinished(
    tools: &[Tool],
    name: &[u8],
    argument: &ScannedArgument,
    untyped: bool,
) -> bool {
    let Some((root, property)) = declared(tools, name)
        .and_then(|(root, properties)| Some((root, property(properties, &argument.name)?)))
    else {
        return true;
    };
    if untyped {
        return argument.is_string && may_be_string(root, property);
    }
    let Some(schema) = resolve(root, property) else {
        return true;
    };
    let typed = |value: &Value| !matches!(value, Value::String(_));
    match schema.get("const") {
        Some(constant) => !typed(constant),
        None => !schema
            .get("enum")
            .and_then(Value::as_array)
            .is_some_and(|values| values.iter().any(typed)),
    }
}

/// The calls of `text`, which starts at the first marker, appended to
/// `calls`, and their byte ranges to `spans`. With `partial`, the one
/// unfinished call ends the list.
pub fn parse_calls(
    text: &[u8],
    markup: &Markup,
    tools: &[Tool],
    calls: &mut Vec<Call>,
    spans: &mut Vec<(usize, usize)>,
    partial: bool,
    host: &mut dyn Host,
) -> Result<(), Error> {
    if !markup.dialect {
        return Ok(());
    }
    // The Qwen opener is not an envelope for this dialect even when the JSON
    // fallback grammar admits both.
    let markers: Vec<&[u8]> = markup
        .markers
        .iter()
        .filter(|marker| !markup.qwen_calls || **marker != markup.qwen_open)
        .map(Vec::as_slice)
        .collect();
    let scanned = host.dialect_scan(text, &markers, partial)?;
    spans.try_reserve(scanned.spans.len())?;
    spans.extend_from_slice(&scanned.spans);
    for invocation in scanned.calls {
        let arguments = read_arguments(
            tools,
            &invocation.name,
            &invocation.arguments,
            markup.untyped_values,
            markup.unenforced_values,
        )?;
        let schema_valid = arguments.len() == invocation.arguments.len();
        let valid = invocation.valid && schema_valid;
        if valid && invocation.complete {
            calls.try_reserve(1)?;
            calls.push(Call { name: utf8(&invocation.name)?, arguments, partial_arguments: None });
            continue;
        }
        if !partial || invocation.name.is_empty() {
            continue;
        }
        let mut call = Call { name: utf8(&invocation.name)?, arguments, partial_arguments: None };
        if let Some(unfinished) = &invocation.unfinished
            && schema_valid
            && streams_unfinished(tools, &invocation.name, unfinished, markup.untyped_values)
        {
            partial_string(&mut call, &utf8(&unfinished.name)?, &utf8(&unfinished.value)?)?;
        }
        if call.partial_arguments.is_none() {
            call.partial_arguments = Some(prefix(&call)?);
        }
        calls.try_reserve(1)?;
        calls.push(call);
        break;
    }
    Ok(())
}
