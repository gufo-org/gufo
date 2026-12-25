//! What schemas that reference themselves or fan out may allocate. The C++
//! tests check that they compile quickly and what they are refused with.
// Counting needs an allocator, and an allocator is unsafe code. This one passes
// every call to the system's unchanged.
#![allow(unsafe_code)]

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::sync::{Arc, Weak};

use crate::envelope::{Calls, Tool};
use crate::error::Failure;
use crate::grammar::Grammar;
use crate::reasoning::Phase;
use crate::syntax::{TaggedArguments, ToolSyntax};
use crate::tests::Sets;
use crate::tools;

const MIB: usize = 1 << 20;

/// Counts what each thread holds, as tests run side by side.
struct Counting;

thread_local! {
    static LIVE: Cell<usize> = const { Cell::new(0) };
    static PEAK: Cell<usize> = const { Cell::new(0) };
}

fn count(added: usize, removed: usize) {
    // Memory another thread allocated may be freed here.
    let live = (LIVE.get() + added).saturating_sub(removed);
    LIVE.set(live);
    PEAK.set(PEAK.get().max(live));
}

// SAFETY: every call goes to `System` with the caller's arguments.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        count(layout.size(), 0);
        // SAFETY: the caller keeps this function's contract, which is the same.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, block: *mut u8, layout: Layout) {
        count(0, layout.size());
        // SAFETY: as above.
        unsafe { System.dealloc(block, layout) }
    }

    unsafe fn realloc(&self, block: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        // The old block lives until the new one is filled.
        count(size, 0);
        count(0, layout.size());
        // SAFETY: as above.
        unsafe { System.realloc(block, layout, size) }
    }
}

#[global_allocator]
static ALLOCATOR: Counting = Counting;

/// The most that `call` holds at once, beyond what is held before it.
fn peak(call: impl FnOnce()) -> usize {
    let before = LIVE.get();
    PEAK.set(before);
    call();
    PEAK.get() - before
}

fn tagged(raw_value_open: &str, typed_value_open: &str) -> ToolSyntax {
    ToolSyntax {
        open: b"<call>".to_vec(),
        name_prefix: b"<function=".to_vec(),
        name_suffix: b">\n".to_vec(),
        close: b"</function></call>".to_vec(),
        tagged: Some(TaggedArguments {
            parameter_open: b"<parameter=".to_vec(),
            raw_value_open: raw_value_open.as_bytes().to_vec(),
            typed_value_open: typed_value_open.as_bytes().to_vec(),
            value_close: b"\n</parameter>\n".to_vec(),
            ..TaggedArguments::default()
        }),
        ..ToolSyntax::default()
    }
}

fn references(target: &str, count: usize) -> String {
    vec![format!(r##"{{"$ref":"#/$defs/{target}"}}"##); count].join(",")
}

#[test]
fn the_counter_sees_allocations() {
    let held = peak(|| drop(std::hint::black_box(vec![0u8; 3 * MIB])));
    assert!((3 * MIB..4 * MIB).contains(&held), "{held}");
}

#[test]
fn recursive_combinators_stay_small() {
    let syntaxes = [None, Some(tagged(">\n", ">\n")), Some(tagged(" text>", " json>"))];
    for kind in ["allOf", "anyOf", "oneOf"] {
        for branches in [2, 12, 32] {
            let schema = format!(
                r##"{{"type":"object","$defs":{{"a":{{"{kind}":[{}]}}}},"properties":{{"x":{{"$ref":"#/$defs/a"}}}}}}"##,
                references("a", branches)
            );
            let held = peak(|| {
                for strict in [false, true] {
                    for syntax in &syntaxes {
                        let grammar =
                            tools::arguments(&schema, strict, syntax.as_ref(), None, &Sets);
                        assert!(strict || grammar.is_ok(), "{schema}: {grammar:?}");
                    }
                    let _ = tools::response(&schema, strict, false, None, &Sets);
                }
            });
            assert!(held < 64 * MIB, "{kind} {branches}: {held}");
        }
    }
}

#[test]
fn fan_out_is_refused_before_it_grows() {
    let (branches, length) = (16, 6);
    let defs: String = (0..length)
        .map(|i| {
            format!(r#""d{i}":{{"anyOf":[{}]}},"#, references(&format!("d{}", i + 1), branches))
        })
        .collect();
    let any_of = format!(r#"{{"anyOf":[{}],"minLength":1}}"#, references("d0", branches));
    for value in [r##"{"$ref":"#/$defs/d0","minLength":1}"##, &any_of] {
        let schema = format!(
            r#"{{"type":"object","$defs":{{{defs}"d{length}":{{"type":"string"}}}},"properties":{{"x":{value}}},"required":["x"],"additionalProperties":false}}"#
        );
        let held = peak(|| {
            let reason = "schema intersection exceeds its resource budget".to_owned();
            let refused = tools::response(&schema, true, false, None, &Sets).err();
            assert_eq!(refused, Some(Failure::Rejected(reason)));
        });
        assert!(held < 256 * MIB, "{held}");
    }
}

/// Two references to the next level at each of 40.
fn levels(keyword: &str) -> String {
    let levels: String = (0..40)
        .map(|i| format!(r#""d{i}":{{"{keyword}":[{}]}},"#, references(&format!("d{}", i + 1), 2)))
        .collect();
    levels + r#""d40":{"type":"integer"}"#
}

/// Properties that all reference `d0`.
fn repeated(count: usize, sibling: &str, definitions: &str) -> String {
    let properties: Vec<_> =
        (0..count).map(|i| format!(r##""p{i}":{{"$ref":"#/$defs/d0"{sibling}}}"##)).collect();
    let properties = properties.join(",");
    format!(r#"{{"type":"object","properties":{{{properties}}},"$defs":{{{definitions}}}}}"#)
}

/// Compiles `schema` in every way, as the C++ test of the same schemas does.
fn repeated_part_stays_small(schema: &str) {
    let keyed = ToolSyntax {
        open: b"<call>".to_vec(),
        close: b"</call>".to_vec(),
        tagged: Some(TaggedArguments {
            parameter_open: b"<".to_vec(),
            raw_value_open: b">".to_vec(),
            typed_value_open: b">".to_vec(),
            value_close: Vec::new(),
            value_close_prefix: b"</".to_vec(),
            value_close_suffix: b">".to_vec(),
            xml_item: b"item".to_vec(),
            ..TaggedArguments::default()
        }),
        ..ToolSyntax::default()
    };
    let native = tagged(">\n", ">\n");
    for strict in [false, true] {
        let held = peak(|| {
            let _ = tools::response(schema, strict, false, None, &Sets);
            for syntax in [&native, &keyed] {
                let _ = tools::arguments(schema, strict, Some(syntax), None, &Sets);
            }
        });
        assert!(held < 160 * MIB, "{}: {held}", &schema[..80]);
    }
}

#[test]
fn copies_of_a_long_description_stay_small() {
    let text = "x".repeat(200_000);
    let long = format!(r#""d0":{{"type":"string","description":"{text}"}}"#);
    repeated_part_stays_small(&repeated(4000, r#","minLength":1"#, &long));
}

#[test]
fn walks_that_branch_at_each_level_stay_small() {
    for keyword in ["anyOf", "oneOf", "allOf"] {
        repeated_part_stays_small(&repeated(3, "", &levels(keyword)));
    }
}

#[test]
fn lookups_in_a_long_list_stay_small() {
    let chain: String =
        (0..50_000).map(|i| format!(r##""d{i}":{{"$ref":"#/$defs/d{}"}},"##, i + 1)).collect();
    repeated_part_stays_small(&format!(
        r##"{{"$ref":"#/$defs/d0","$defs":{{{chain}"d50000":{{"type":"object","properties":{{}}}}}}}}"##
    ));
    let names: Vec<_> = (0..30_000).map(|i| format!(r#""j{i}""#)).collect();
    let properties: Vec<_> = names.iter().map(|name| format!("{name}:{{}}")).collect();
    let (names, properties) = (names.join(","), properties.join(","));
    repeated_part_stays_small(&format!(
        r#"{{"type":"object","properties":{{{properties}}},"required":[{names}]}}"#
    ));
}

#[test]
fn a_long_closing_tag_stays_small() {
    let name = "a".repeat(100_000);
    repeated_part_stays_small(&format!(
        r#"{{"type":"object","properties":{{"{name}":{{"type":"string"}}}}}}"#
    ));
}

/// The caches hold a number of grammars, but large ones must not add up. Each of
/// these takes a third of the budget. Other tests can only evict more.
#[test]
fn few_large_grammars_stay_cached() {
    let syntax = tagged(">\n", ">\n");
    let mut kept: Vec<[Weak<Grammar>; 3]> = Vec::new();
    for variant in 0..12 {
        let properties: Vec<_> = (0..400)
            .map(|i| {
                let maximum = variant * 10_000 + i;
                format!(
                    r#""x{i}":{{"type":"integer","minimum":-1700000000000000,"maximum":{maximum}}}"#
                )
            })
            .collect();
        let schema = format!(r#"{{"type":"object","properties":{{{}}}}}"#, properties.join(","));
        let mut left = crate::work::MAX_REQUEST;
        let arguments =
            tools::arguments(&schema, false, Some(&syntax), Some(&mut left), &Sets).unwrap();
        let used = crate::work::MAX_REQUEST - left;
        assert!(used < crate::work::MAX_SCHEMA && used > crate::work::MAX_CACHED / 4, "{used}");
        let one = Arc::downgrade(&arguments);
        let tool = Tool { name: b"f".to_vec(), arguments };
        let calls = Calls { required: true, parallel: false };
        let all =
            tools::with_tools(None, vec![tool], calls, Some(syntax.clone())).unwrap().unwrap();
        let phase = Phase {
            close: b"</think>".to_vec(),
            open: Vec::new(),
            strict: 0,
            open_required: false,
        };
        let reasoning = tools::with_reasoning(Arc::clone(&all), phase).unwrap();
        kept.push([one, Arc::downgrade(&all), Arc::downgrade(&reasoning)]);
    }
    for kind in 0..3 {
        let alive = kept.iter().filter(|kept| kept[kind].strong_count() > 0).count();
        assert!(alive <= 3, "{kind}: {alive}");
    }
}
