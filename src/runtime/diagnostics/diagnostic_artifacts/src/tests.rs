//! `tests/reports`: each `.report` file has the measured values, and
//! `.expected` the JSON and the text that the C++ writer, which this crate
//! replaced, made of them; the speeds in the text are corrected to two
//! decimals.

use std::fs;
use std::path::{Path, PathBuf};
use std::time::Duration;

use gufo_json::{Limits, Object, Value, parse_value};

use crate::allocation::{self, Machine, Pages, Phase, parse_working_set};
use crate::bandwidth::{self, measure_cpu};
use crate::format::significant;
use crate::validator::Validation;

fn reports() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/reports")
}

/// The fields of a line; `~`, `^` and a backquote stand for a line end, a tab
/// and a carriage return.
fn fields(text: &str) -> Vec<Vec<u8>> {
    let plain = text.replace('~', "\n").replace('^', "\t").replace('`', "\r");
    plain.split('|').map(|field| field.as_bytes().to_vec()).collect()
}

fn number<T: std::str::FromStr>(field: &[u8]) -> T
where
    T::Err: std::fmt::Debug,
{
    std::str::from_utf8(field).unwrap().parse().unwrap()
}

fn samples(text: &str) -> Vec<f64> {
    text.split_whitespace().map(|word| word.parse().unwrap()).collect()
}

fn lines(text: &str) -> impl Iterator<Item = (&str, &str)> {
    let lines = text.lines().filter(|line| !line.is_empty() && !line.starts_with('#'));
    lines.map(|line| line.split_once(' ').unwrap_or((line, "")))
}

const TIMESTAMP: &[u8] = b"2026-01-02T03:04:05Z";
const REVISION: &[u8] = b"abc1234";

fn bandwidth_report(text: &str) -> bandwidth::Report {
    let mut report = bandwidth::Report {
        fingerprint_id: "a".repeat(64),
        engine_revision: REVISION.to_vec(),
        timestamp: TIMESTAMP.to_vec(),
        options: bandwidth::Options {
            warmup: 0,
            repetitions: 0,
            duration_ms: 0,
            working_set_bytes: bandwidth::WORKING_SET,
        },
        paths: Vec::new(),
    };
    for (key, rest) in lines(text) {
        let of = fields(rest);
        match key {
            "options" => {
                report.options.warmup = number(&of[0]);
                report.options.repetitions = number(&of[1]);
                report.options.duration_ms = number(&of[2]);
            }
            "bandwidth" => report.paths.push(bandwidth::PathResult {
                backend: of[0].clone(),
                path_name: of[1].clone(),
                allocation_type: of[2].clone(),
                working_set_bytes: number(&of[3]),
                warmup_runs: number(&of[4]),
                elapsed_ms: number(&of[5]),
                sentinel_verified: of[6] == b"1",
                status: of[7].clone(),
                reason: of[8].clone(),
                samples: Vec::new(),
            }),
            "samples" => report.paths.last_mut().unwrap().samples = samples(rest),
            _ => panic!("unknown line {key}"),
        }
    }
    report
}

fn machine() -> Machine {
    Machine {
        fingerprint_id: "a".repeat(64),
        fingerprint_json: b"{\n  \"schemaVersion\": \"1.0.0\"\n}\n".to_vec(),
        kernel_release: b"7.3.7".to_vec(),
        rocm_version: b"10.1.0".to_vec(),
        gpu_architecture: b"gfx1151".to_vec(),
        compute_units: 40,
        gpu_power_mode: b"auto".to_vec(),
        gpu_clock_state: b"un\"known".to_vec(),
        memory_total_bytes: 132_566_831_104,
        memory_available_bytes: 125_070_118_912,
        memory_type: b"LPDDR5X (Unified)".to_vec(),
    }
}

fn allocation_report(text: &str) -> allocation::Report {
    let options = allocation::Options {
        warmup: 0,
        repetitions: 0,
        transfer_chunk_bytes: allocation::TRANSFER_CHUNK,
        working_set_bytes: Vec::new(),
    };
    let mut report = allocation::Report::new(
        REVISION.to_vec(),
        TIMESTAMP.to_vec(),
        options,
        machine(),
        Pages::default(),
        Vec::new(),
    );
    let mut limitations: Vec<&'static str> = Vec::new();
    for (key, rest) in lines(text) {
        let of = fields(rest);
        match key {
            "options" => {
                report.options.warmup = number(&of[0]);
                report.options.repetitions = number(&of[1]);
            }
            "sizes" => {
                report.options.working_set_bytes = of.iter().map(|size| number(size)).collect();
            }
            "pages" => {
                report.pages = Pages {
                    size_bytes: number(&of[0]),
                    huge_total: number(&of[1]),
                    huge_size_bytes: number(&of[2]),
                };
            }
            "limit" => limitations.push(rest.to_owned().leak()),
            "path" => report.paths.push(allocation::PathResult {
                path_name: of[0].clone(),
                allocation_api: of[1].clone(),
                flags: of[2].clone(),
                status: of[3].clone(),
                reason: of[4].clone(),
                pointer_memory_type: of[5].clone(),
                residency_evidence: of[6].clone(),
                placement_inference: of[7].clone(),
                working_set_bytes: number(&of[8]),
                expected_checksum: number(&of[9]),
                cpu_checksum: number(&of[10]),
                gpu_checksum: number(&of[11]),
                checksum_verified: of[12] == b"1",
                managed: of[13] == b"1",
                phases: Vec::new(),
            }),
            "phase" => report.paths.last_mut().unwrap().phases.push(Phase {
                name: of[0].clone(),
                operation: of[1].clone(),
                unit: of[2].clone(),
                status: of[3].clone(),
                reason: of[4].clone(),
                minor_faults: number(&of[5]),
                major_faults: number(&of[6]),
                samples: Vec::new(),
            }),
            "samples" => {
                let path = report.paths.last_mut().unwrap();
                path.phases.last_mut().unwrap().samples = samples(rest);
            }
            _ => panic!("unknown line {key}"),
        }
    }
    report.limitations = limitations.leak();
    report
}

#[test]
fn reports_are_as_recorded() {
    let mut count = 0;
    for entry in fs::read_dir(reports()).unwrap() {
        let path = entry.unwrap().path();
        if path.extension().is_none_or(|extension| extension != "report") {
            continue;
        }
        let text = fs::read_to_string(&path).unwrap();
        let name = path.file_stem().unwrap().to_str().unwrap();
        let mut found = Vec::new();
        let (json, human) = if name.starts_with("bandwidth") {
            let report = bandwidth_report(&text);
            (report.json(), report.human())
        } else {
            let report = allocation_report(&text);
            found.extend_from_slice(
                format!("=== success {}\n", u8::from(report.success())).as_bytes(),
            );
            (report.json(), report.human())
        };
        for part in [b"=== json\n", &json[..], b"=== text\n", &human] {
            found.extend_from_slice(part);
        }
        let expected = fs::read_to_string(path.with_extension("expected")).unwrap();
        let found = String::from_utf8(found).unwrap();
        for (index, (found, expected)) in found.lines().zip(expected.lines()).enumerate() {
            assert_eq!(found, expected, "{name}.expected:{}", index + 1);
        }
        assert_eq!(found, expected, "{name}.expected");
        count += 1;
    }
    assert_eq!(count, fs::read_dir(reports()).unwrap().count() / 2);
    assert!(count > 0);
}

#[test]
fn numbers_have_the_form_of_c() {
    for (value, digits, text) in [
        (0.0, 6, "0"),
        (100.0, 6, "100"),
        (999_999.5, 6, "1e+06"),
        (999_999.4, 6, "999999"),
        (0.0001, 6, "0.0001"),
        (0.000_099_999_95, 6, "0.0001"),
        (0.000_01, 6, "1e-05"),
        (1e300, 12, "1e+300"),
        (-2.5, 12, "-2.5"),
        (1.0 / 3.0, 12, "0.333333333333"),
    ] {
        assert_eq!(significant(value, digits), text);
    }
}

#[test]
fn ninety_five_percent_do_not_exceed_the_p95() {
    for count in 1..=400_u32 {
        let samples: Vec<f64> = (1..=count).rev().map(f64::from).collect();
        let place = (f64::from(count) * 0.95).ceil();
        assert_eq!(crate::statistics::Statistics::of(&samples).p95, place, "{count} samples");
    }
}

#[test]
fn sizes_are_positive_and_fit() {
    assert_eq!(parse_working_set(b"64,1024,52126"), Ok(vec![64 << 20, 1024 << 20, 52126 << 20]));
    assert_eq!(parse_working_set(b"17592186044415"), Ok(vec![17_592_186_044_415 << 20]));
    for text in ["", ",", "64,", ",64", "1,,2", "0", "64,invalid", "+1", " 1", "17592186044416"] {
        assert!(parse_working_set(text.as_bytes()).is_err(), "{text}");
    }
}

/// With a clock of its own, so that the speed of the machine does not matter.
#[test]
fn a_measurement_goes_on_until_count_and_time_are_reached() {
    for (repetitions, duration_ms, step, count) in
        [(5, 0, 1, 5), (1, 20, 7, 3), (1, 20, 10, 2), (1, 20, 40, 1), (4, 20, 7, 4)]
    {
        let options =
            bandwidth::Options { warmup: 0, repetitions, duration_ms, working_set_bytes: 1 };
        let (mut now, mut runs) = (Duration::ZERO, Vec::new());
        let clock = || {
            now += Duration::from_millis(step);
            now
        };
        let path = bandwidth::measure(&options, "path", clock, |run| {
            runs.push(run);
            (0.5, 1e9)
        });
        assert_eq!(path.samples, vec![2.0; count]);
        assert_eq!(runs, (0..count).collect::<Vec<_>>());
        assert_eq!(path.elapsed_ms.round(), (count as u64 * step) as f64);
    }
}

#[test]
fn the_processor_is_measured_as_long_and_as_often_as_asked() {
    let mut options = bandwidth::Options {
        warmup: 1,
        repetitions: 5,
        duration_ms: 0,
        working_set_bytes: 1 << 20,
    };
    let sum = |bytes: &[u8]| bytes.iter().map(|&byte| u64::from(byte)).sum();
    let paths = measure_cpu(&options, sum);
    let names: Vec<_> = paths.iter().map(|path| &path.path_name[..]).collect();
    assert_eq!(names, [&b"cpu_copy"[..], b"cpu_read", b"cpu_write"]);
    for path in &paths {
        assert!(path.sentinel_verified && path.status == b"completed");
        assert_eq!((path.samples.len(), path.warmup_runs), (5, 1));
        assert!(path.samples.iter().all(|&sample| sample > 0.0) && path.elapsed_ms > 0.0);
    }
    (options.repetitions, options.duration_ms) = (1, 20);
    for path in measure_cpu(&options, sum) {
        // A slow machine needs only one sample for it.
        assert!(!path.samples.is_empty() && path.elapsed_ms >= 20.0);
    }
}

#[test]
fn without_hip_every_path_is_unsupported() {
    let options = allocation::Options {
        warmup: 1,
        repetitions: 5,
        transfer_chunk_bytes: allocation::TRANSFER_CHUNK,
        working_set_bytes: vec![1 << 20, 2 << 20],
    };
    let report = allocation::Report::uncompiled(TIMESTAMP.to_vec(), options, machine());
    assert!(report.success());
    let found = [b"=== json\n", &report.json()[..], b"=== text\n", &report.human()].concat();
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/uncompiled.expected");
    assert_eq!(String::from_utf8(found).unwrap(), fs::read_to_string(path).unwrap());
}

/// `tests/artifacts.txt` has the artifacts, `.expected` what the C++ validator
/// said of each: as JSON on the first line and as text below it.
#[test]
fn artifacts_are_judged_as_recorded() {
    let read = |name: &str| {
        fs::read_to_string(Path::new(env!("CARGO_MANIFEST_DIR")).join("tests").join(name)).unwrap()
    };
    let blocks = |text: &str| -> Vec<(String, String)> {
        let blocks = text.strip_prefix("== ").unwrap().split("\n== ");
        let blocks = blocks.map(|block| block.split_once('\n').unwrap());
        blocks
            .map(|(name, body)| (name.to_owned(), body.trim_end_matches('\n').to_owned()))
            .collect()
    };
    let (artifacts, expected) = (read("artifacts.txt"), read("artifacts.expected"));
    let (artifacts, expected) = (blocks(&artifacts), blocks(&expected));
    assert_eq!(artifacts.len(), expected.len());
    for ((name, content), (_, expected)) in artifacts.iter().zip(&expected) {
        let found = Validation::of(content.as_bytes());
        let text = [found.json(), found.human()].concat();
        assert_eq!(String::from_utf8(text).unwrap().trim_end_matches('\n'), expected, "{name}");
        assert_eq!(found.is_valid(), expected.contains(": [VALID]"), "{name}");
    }
}

#[test]
fn a_file_is_read_up_to_the_limit() {
    let path = std::env::temp_dir().join(format!("gufo-artifact-{}", std::process::id()));
    let missing = String::from_utf8(Validation::of_file(&path).human()).unwrap();
    assert!(missing.contains(&format!("Could not open artifact file: {}\n", path.display())));
    // A complete artifact, then more than the limit allows.
    fs::write(&path, [&b"{}"[..], &vec![b' '; 16 << 20]].concat()).unwrap();
    let large = String::from_utf8(Validation::of_file(&path).human()).unwrap();
    // As much as it allows.
    fs::write(&path, [&b"{}"[..], &vec![b' '; (16 << 20) - 2]].concat()).unwrap();
    let small = String::from_utf8(Validation::of_file(&path).human()).unwrap();
    fs::remove_file(&path).unwrap();
    assert!(large.contains("Artifact exceeds the 16 MiB limit"));
    assert!(small.contains("Expected string 'schemaVersion'"));
}

/// Whether `value` has what `schema` requires; the keywords the two schemas use
/// besides `pattern`.
fn follows(value: &Value, schema: &Value, at: &str) {
    let kind = schema.get("type").and_then(Value::as_str).unwrap_or_default();
    let number = value.as_number().map(gufo_json::Number::value);
    let fits = match kind {
        "object" => value.as_object().is_some(),
        "array" => value.as_array().is_some(),
        "string" => value.as_str().is_some(),
        "boolean" => value.as_bool().is_some(),
        "number" => number.is_some(),
        "integer" => number.is_some_and(|number| number.fract() == 0.0),
        "" => true,
        _ => panic!("{at}: unknown type {kind}"),
    };
    assert!(fits, "{at} is no {kind}");
    if let Some(expected) = schema.get("const") {
        assert_eq!(value, expected, "{at}");
    }
    if let Some(allowed) = schema.get("enum").and_then(Value::as_array) {
        assert!(allowed.contains(value), "{at}");
    }
    if let Some(minimum) = schema.get("minimum").and_then(Value::as_number) {
        assert!(number.unwrap() >= minimum.value(), "{at}");
    }
    for name in schema.get("required").and_then(Value::as_array).unwrap_or_default() {
        assert!(value.get(name.as_str().unwrap()).is_some(), "{at} has no {name:?}");
    }
    let properties = schema.get("properties").and_then(Value::as_object);
    for (name, schema) in properties.map(Object::members).unwrap_or_default() {
        if let Some(member) = value.get(name) {
            follows(member, schema, &format!("{at}.{name}"));
        }
    }
    if let (Some(items), Some(schema)) = (value.as_array(), schema.get("items")) {
        items.iter().for_each(|item| follows(item, schema, &format!("{at}[]")));
    }
}

#[test]
fn reports_follow_their_schemas() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests");
    let read = |path: &str| fs::read_to_string(root.join(path)).unwrap();
    let parse = |text: &[u8]| parse_value(text, Limits::NONE).unwrap();
    let bandwidth = bandwidth_report(&read("reports/bandwidth.report")).json();
    let allocation = allocation_report(&read("reports/allocation.report")).json();
    for (name, report) in [("bandwidth", bandwidth), ("allocation", allocation)] {
        let schema = parse(read(&format!("schemas/{name}.json")).as_bytes());
        follows(&parse(&report), &schema, name);
        assert!(Validation::of(&report).is_valid(), "{name}");
    }
}

#[test]
fn text_speeds_keep_their_hundredths() {
    let shown = [12.05, 12.5, 12.0, 0.05, 0.075, 12.999].map(crate::bandwidth::speed);
    assert_eq!(shown, ["12.05", "12.50", "12.00", "0.05", "0.07", "13.00"]);
}
