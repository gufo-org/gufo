//! The grammars requests ask for, by the text of their schemas.

use std::hash::Hash;
use std::sync::{Arc, LazyLock};

use gufo_json::{Limits, Value, ValueError, parse_value};

use crate::cache::{Compiled, Recent, Schemas};
use crate::compiler::{Arena, Compiler, Context, Mode, closed_properties, has_property_schemas};
use crate::envelope::{self, Calls, Tool};
use crate::error::{Failure, Result, invalid, supported};
use crate::grammar::Grammar;
use crate::json;
use crate::reasoning::{self, Phase};
use crate::regex::UnicodeSets;
use crate::syntax::{TaggedArguments, ToolSyntax, ValueSyntax};
use crate::work::{self, Work};

const MAX_SCHEMA_BYTES: usize = 2 * 1024 * 1024;

fn check_size(schema: &str) -> Result<()> {
    if schema.len() > MAX_SCHEMA_BYTES {
        return invalid("maximum schema size is 2 MiB");
    }
    Ok(())
}

fn parse(schema: &str) -> Result<Value> {
    match parse_value(schema.as_bytes(), Limits::NONE) {
        Ok(schema) => Ok(schema),
        Err(ValueError::Rejected(reason)) => {
            Err(Failure::Unreadable(format!("JSON parse error: {reason}")))
        }
        Err(_) => Err(Failure::NoMemory),
    }
}

/// How a tool's arguments are spelled: only this decides their grammar.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ArgumentSyntax {
    Tagged(TaggedArguments),
    Values(ValueSyntax),
}

impl ArgumentSyntax {
    pub fn of(syntax: Option<&ToolSyntax>) -> Result<Self> {
        match syntax {
            None => Ok(Self::Values(ValueSyntax::default())),
            Some(ToolSyntax { tagged: Some(tags), .. }) => {
                tags.check()?;
                Ok(Self::Tagged(tags.clone()))
            }
            Some(syntax) => Ok(Self::Values(syntax.values.clone())),
        }
    }
}

/// The grammar of `schema` from `cache` or `build`, for the request that has
/// `request` work left. A cached grammar costs what its compile did: otherwise
/// the answer to a request would depend on the requests before it, and differ
/// between ranks. Beyond the budget a best-effort schema gets `open`, and any
/// other is refused.
fn budgeted<Options: Ord + Hash>(
    cache: &Schemas<Options>,
    (schema, options): (&str, Options),
    request: Option<&mut u64>,
    build: impl FnOnce(Work) -> (Result<Arc<Grammar>>, u64),
    open: Option<&dyn Fn() -> Result<Arc<Grammar>>>,
) -> Result<Arc<Grammar>> {
    let budget = request.as_deref().map_or(work::MAX_SCHEMA, |left| work::MAX_SCHEMA.min(*left));
    let work = Work::new(budget);
    let (result, used) = match cache.find(schema, &options) {
        Some(Compiled { grammar, work: cost }) => {
            (work.charge(cost).map(|()| grammar), work.used())
        }
        None => match work.charge(schema.len() as u64) {
            Err(refused) => (Err(refused), budget),
            Ok(()) => {
                let (built, work) = build(work);
                let insert = |grammar| cache.insert(schema, options, Compiled { grammar, work });
                (if work < budget { built.map(insert) } else { built }, work)
            }
        },
    };
    if let Some(left) = request {
        *left -= used;
    }
    match result {
        // Best-effort compiles go on without a part that failed, so what they
        // leave out would depend on the budget.
        Ok(_) if used == budget => {}
        Err(ref failure) if failure.is_schema() && used == budget => {
            if open.is_none() && budget == work::MAX_SCHEMA {
                return result;
            }
        }
        result => return result,
    }
    match open {
        Some(open) => open(),
        None if budget == work::MAX_SCHEMA => invalid(work::REFUSAL),
        None => invalid("the request's schemas exceed their work budget"),
    }
}

struct NoSets;

impl UnicodeSets for NoSets {
    fn resolve(&self, _: &str) -> Result<Option<crate::chars::Chars>> {
        Ok(None)
    }
}

/// Any JSON object.
pub fn object() -> Result<Arc<Grammar>> {
    static ANY: LazyLock<Result<Arc<Grammar>>> = LazyLock::new(|| {
        let context = Context::new(&NoSets);
        let (schema, arena) = (Value::Null, Arena::default());
        let compiler =
            Compiler::new(&schema, Mode::default(), ValueSyntax::default(), &context, &arena)?;
        compiler.compile_any_object().map(Arc::new)
    });
    ANY.clone()
}

/// A response format.
pub fn response(
    schema: &str,
    strict: bool,
    open_objects: bool,
    request: Option<&mut u64>,
    sets: &dyn UnicodeSets,
) -> Result<Arc<Grammar>> {
    static CACHE: Schemas<(bool, bool)> = Schemas::new();
    check_size(schema)?;
    let build = |work| {
        let context = Context::within(sets, work);
        let compile = || {
            let (schema, arena) = (parse(schema)?, Arena::default());
            let mode = Mode { strict, open_response_objects: open_objects, ..Mode::default() };
            Compiler::new(&schema, mode, ValueSyntax::default(), &context, &arena)?
                .compile()
                .map(Arc::new)
        };
        (compile(), context.work().used())
    };
    budgeted(&CACHE, (schema, (strict, open_objects)), request, build, None)
}

/// Any arguments.
pub fn open_arguments(syntax: &ArgumentSyntax, sets: &dyn UnicodeSets) -> Result<Arc<Grammar>> {
    static CACHE: Recent<ArgumentSyntax> = Recent::new();
    CACHE.get_or(syntax.clone(), |syntax| {
        let context = Context::new(sets);
        let (schema, arena) = (json::object([])?, Arena::default());
        let compiler = |tool, values| {
            Compiler::new(&schema, Mode { tool, ..Mode::default() }, values, &context, &arena)
        };
        match syntax {
            ArgumentSyntax::Tagged(tags) => {
                compiler(false, ValueSyntax::default())?.compile_open_parameters(tags)
            }
            ArgumentSyntax::Values(values) => compiler(true, values.clone())?.compile_any_object(),
        }
    })
}

/// A tool's arguments. Ordinary agent tools may allow extra nested properties:
/// without `strict` they keep their requirements and types, and what cannot be
/// enforced is guidance.
pub fn arguments(
    schema: &str,
    strict: bool,
    syntax: Option<&ToolSyntax>,
    request: Option<&mut u64>,
    sets: &dyn UnicodeSets,
) -> Result<Arc<Grammar>> {
    static JSON: Schemas<(bool, ArgumentSyntax)> = Schemas::new();
    static NATIVE: Schemas<(bool, ArgumentSyntax)> = Schemas::new();
    let native = syntax.is_some();
    let cache = if native { &NATIVE } else { &JSON };
    let syntax = ArgumentSyntax::of(syntax)?;
    check_size(schema)?;
    let open = || if native { open_arguments(&syntax, sets) } else { object() };
    let build = |work| {
        let context = Context::within(sets, work);
        let compile = || {
            let schema = parse(schema)?;
            let arena = Arena::default();
            let normalized = if strict { schema.clone() } else { normalize(&schema)? };
            let request =
                Arguments { schema: &schema, normalized: &normalized, strict, context: &context };
            if native {
                return request.compile_native(&syntax, &arena);
            }
            match request.validate(&arena)? {
                Validated { grammar: Some(grammar), any: false, .. } => Ok(Arc::new(grammar)),
                _ => object(),
            }
        };
        (compile(), context.work().used())
    };
    let key = (schema, (strict, syntax.clone()));
    budgeted(cache, key, request, build, if strict { None } else { Some(&open) })
}

/// The schema as an object with only its declared properties, where it does not
/// say otherwise.
fn normalize(schema: &Value) -> Result<Value> {
    // A schema that is no object declares no arguments.
    let mut schema = match schema {
        Value::Object(_) => schema.clone(),
        _ => json::object([])?,
    };
    // A root reference already supplies the object schema. Injecting an empty,
    // closed sibling object would intersect away its declared arguments.
    if json::has(&schema, "$ref") {
        return Ok(schema);
    }
    if !json::has(&schema, "type") {
        json::set(&mut schema, "type", Value::String("object".to_owned()))?;
    }
    // Finite object values also supply their own fields.
    if !json::has_any(&schema, &["const", "enum"]) {
        if !json::has(&schema, "properties") {
            json::set(&mut schema, "properties", json::object([])?)?;
        }
        if !json::has(&schema, "additionalProperties") {
            json::set(&mut schema, "additionalProperties", Value::Bool(false))?;
        }
    }
    Ok(schema)
}

struct Arguments<'a> {
    schema: &'a Value,
    normalized: &'a Value,
    strict: bool,
    context: &'a Context<'a>,
}

/// What the JSON grammar, which every route compiles first, says of a schema.
struct Validated {
    grammar: Option<Grammar>,
    /// The schema has keywords that are only guidance.
    best_effort: bool,
    /// An untyped, open schema: any argument object, before the exceptions of
    /// each syntax.
    any: bool,
}

impl<'a> Arguments<'a> {
    fn compiler(
        &self,
        best_effort: bool,
        values: ValueSyntax,
        arena: &'a Arena,
    ) -> Result<Compiler<'a>> {
        let mode = Mode {
            strict: self.strict,
            tool: true,
            ignore_unknown_keys: best_effort && !self.strict,
            ..Mode::default()
        };
        Compiler::new(self.normalized, mode, values, self.context, arena)
    }

    /// `None` where the schema is at fault, which a strict tool refuses.
    fn unless_strict<T>(&self, result: Result<T>) -> Result<Option<T>> {
        if self.strict { result.map(Some) } else { supported(result) }
    }

    fn validate(&self, arena: &'a Arena) -> Result<Validated> {
        let compile =
            |best_effort| self.compiler(best_effort, ValueSyntax::default(), arena)?.compile();
        // As in llama.cpp, a required call uses the same argument grammar as
        // an optional one; tool_choice only decides whether a call must happen.
        let mut grammar = self.unless_strict(compile(false))?;
        let best_effort = grammar.is_none();
        if best_effort {
            // Unsupported keywords must not discard supported nested
            // requirements, bounds or finite values.
            grammar = supported(compile(true))?;
        }
        let properties = self.schema.get("properties").map_or(0, json::size);
        let additional = self.schema.get("additionalProperties");
        let untyped = !self.strict
            && properties == 0
            && additional.is_none_or(|extra| extra.as_bool().is_some())
            && !json::has_any(self.schema, &["const", "enum", "anyOf", "$ref"]);
        // The same decision on every route: a JSON-only neighbor must not turn
        // a best-effort tool into an empty-arguments grammar (#324).
        let any = grammar.is_some()
            && untyped
            && !closed_properties(self.schema, best_effort)
            && (best_effort || additional.and_then(Value::as_bool) == Some(true));
        Ok(Validated { grammar, best_effort, any })
    }

    fn compile_native(&self, syntax: &ArgumentSyntax, arena: &'a Arena) -> Result<Arc<Grammar>> {
        let Validated { grammar, best_effort, any } = self.validate(arena)?;
        let open = || open_arguments(syntax, self.context.sets);
        let compiler = |best_effort, values| self.compiler(best_effort, values, arena);
        let tags = match syntax {
            ArgumentSyntax::Values(values) => {
                // The JSON grammar validated the schema; spell the same
                // contract natively. A native syntax has no second call form
                // to fall back to: a best-effort tool keeps its envelope with
                // any argument object.
                if any || grammar.is_none() {
                    return open();
                }
                let native = compiler(best_effort, values.clone()).and_then(Compiler::compile);
                return self.unless_strict(native)?.map_or_else(open, |g| Ok(Arc::new(g)));
            }
            ArgumentSyntax::Tagged(tags) => tags,
        };
        // Native tags retain the syntax already taught by each model's chat
        // template, unlike an injected JSON envelope.
        if any && !(tags.untyped() && has_property_schemas(self.schema)) {
            return open();
        }
        if grammar.is_some() {
            let exact = compiler(best_effort, ValueSyntax::default())
                .and_then(|compiler| compiler.compile_tool_parameters(tags));
            if let Some(grammar) = self.unless_strict(exact)?.flatten() {
                return Ok(Arc::new(grammar));
            }
        }
        // Never switch a native model to a JSON envelope: one tool's schema
        // would change every call's syntax and contradict the chat template
        // and history (#383). Keep native tags and enforce what they can
        // carry, as llama.cpp.
        let mode =
            Mode { strict: self.strict, tool: true, ignore_unknown_keys: true, ..Mode::default() };
        let loose =
            Compiler::new(self.normalized, mode, ValueSyntax::default(), self.context, arena)
                .and_then(|compiler| compiler.compile_loose_tool_parameters(tags));
        supported(loose)?.map_or_else(open, |grammar| Ok(Arc::new(grammar)))
    }
}

/// Compiled grammars are equal only when they are the same one.
#[derive(Clone)]
struct Same(Arc<Grammar>);

impl PartialEq for Same {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
}

#[derive(PartialEq)]
struct ToolsKey {
    answer: Option<Same>,
    tools: Vec<(Vec<u8>, Same)>,
    calls: Calls,
    syntax: Option<ToolSyntax>,
}

/// `answer` and calls of `tools`; `answer` itself without any.
pub fn with_tools(
    answer: Option<Arc<Grammar>>,
    tools: Vec<Tool>,
    calls: Calls,
    syntax: Option<ToolSyntax>,
) -> Result<Option<Arc<Grammar>>> {
    static CACHE: Recent<ToolsKey> = Recent::new();
    if let Some(syntax) = &syntax {
        // NAME[ARGS]{...}
        let ends_itself = !syntax.name_suffix.is_empty()
            && syntax.tagged.is_none()
            && !syntax.values.keyword_root;
        if syntax.open.is_empty() || (syntax.close.is_empty() && !ends_itself) {
            return invalid("a tool syntax needs open and close literals");
        }
    }
    if tools.is_empty() {
        return Ok(answer);
    }
    let key = ToolsKey {
        answer: answer.clone().map(Same),
        tools: tools
            .iter()
            .map(|tool| (tool.name.clone(), Same(Arc::clone(&tool.arguments))))
            .collect(),
        calls,
        syntax,
    };
    let built = CACHE.get_or(key, |key| {
        envelope::with_tools(answer.as_ref(), &tools, calls, key.syntax.as_ref(), &*object()?)
    });
    built.map(Some)
}

pub fn without_tools(syntax: Option<ToolSyntax>, end: Vec<u8>) -> Result<Arc<Grammar>> {
    static CACHE: Recent<(Option<ToolSyntax>, Vec<u8>)> = Recent::new();
    if syntax.as_ref().is_some_and(|syntax| syntax.open.is_empty()) {
        return invalid("a tool syntax needs an open literal");
    }
    CACHE.get_or((syntax, end), |(syntax, end)| {
        envelope::without_tools(syntax.as_ref(), end, &*object()?)
    })
}

pub fn with_reasoning(answer: Arc<Grammar>, phase: Phase) -> Result<Arc<Grammar>> {
    static CACHE: Recent<(Same, Phase)> = Recent::new();
    CACHE.get_or((Same(answer), phase), |(answer, phase)| {
        reasoning::with_reasoning(&answer.0, phase)
    })
}
