use super::*;
use crate::dataset::tests::pinned_suite_path;
use gufo_json::{Limits, parse_value};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpListener;
use std::sync::{Arc, Mutex};
use std::thread;

#[test]
fn sanitized_commands() {
    let mut options = EvalOptions::default();
    assert_eq!(sanitized_command(&options), "gufo eval --output <output>");
    options.base_url = "http://h".into();
    options.questions = 3;
    options.greedy = true;
    assert_eq!(
        sanitized_command(&options),
        "gufo eval --base-url <endpoint> --questions 3 --greedy --output <output>"
    );
}

#[test]
fn evaluator_states() {
    assert_eq!(evaluator_state("unknown"), "unknown");
    assert_eq!(evaluator_state("abc123"), "clean");
    assert_eq!(evaluator_state("abc123-dirty"), "dirty");
}

#[test]
fn output_paths_print_quoted() {
    assert_eq!(quoted(Path::new(r#"a "b"\c.json"#)), br#""a \"b\"\\c.json""#);
}

#[test]
fn reports_are_replaced_whole() {
    let directory = std::env::temp_dir().join(format!("gufo-eval-report-{}", std::process::id()));
    std::fs::create_dir_all(&directory).unwrap();
    let output = directory.join("r.json");
    write_report(&output, &object_of([("a", number(1.0))])).unwrap();
    assert_eq!(std::fs::read_to_string(&output).unwrap(), "{\"a\":1}\n");
    assert_eq!(write_report(Path::new(""), &object()), Err("--output is required"));
    assert_eq!(
        write_report(&directory.join("missing/r.json"), &object()),
        Err("cannot create output file")
    );
    // Renaming over a directory fails, and the temporary file goes away.
    std::fs::create_dir_all(directory.join("dir")).unwrap();
    assert_eq!(write_report(&directory.join("dir"), &object()), Err("cannot finalize output file"));
    assert_eq!(std::fs::read_dir(&directory).unwrap().count(), 2);
    std::fs::remove_dir_all(&directory).unwrap();
}

/// A server answering `GET /models` with one model and each completion
/// request with the next reply of `replies`; records request bodies.
fn fixture(replies: Vec<(u16, String)>) -> (String, Arc<Mutex<Vec<String>>>) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let base = format!("http://{}/v1", listener.local_addr().unwrap());
    let bodies = Arc::new(Mutex::new(Vec::new()));
    let recorded = Arc::clone(&bodies);
    thread::spawn(move || {
        let mut replies = replies.into_iter();
        for stream in listener.incoming() {
            let mut stream = stream.unwrap();
            let mut reader = BufReader::new(stream.try_clone().unwrap());
            let mut line = String::new();
            reader.read_line(&mut line).unwrap();
            let mut length = 0;
            loop {
                let mut header = String::new();
                reader.read_line(&mut header).unwrap();
                if header == "\r\n" || header.is_empty() {
                    break;
                }
                if let Some(value) = header.to_ascii_lowercase().strip_prefix("content-length:") {
                    length = value.trim().parse().unwrap();
                }
            }
            let mut body = vec![0; length];
            reader.read_exact(&mut body).unwrap();
            let (status, reply) = if line.starts_with("GET") {
                (200, r#"{"data":[{"id":"fixture-model","owned_by":"me"}]}"#.to_owned())
            } else {
                recorded.lock().unwrap().push(String::from_utf8(body).unwrap());
                replies.next().unwrap_or((500, String::new()))
            };
            let head = format!(
                "HTTP/1.1 {status} X\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                reply.len()
            );
            stream.write_all(head.as_bytes()).unwrap();
            stream.write_all(reply.as_bytes()).unwrap();
        }
    });
    (base, bodies)
}

fn completion(content: &str, finish: &str) -> (u16, String) {
    (
        200,
        format!(
            r#"{{"choices":[{{"message":{{"content":"{content}"}},"finish_reason":"{finish}"}}],"usage":{{"completion_tokens":4}}}}"#
        ),
    )
}

#[test]
fn evaluates_and_reports_each_case() {
    let (base, bodies) = fixture(vec![
        completion("Answer: B", "stop"),
        completion("Answer: A sk-key", "length"),
        (400, r#"{"error":{"code":"context_length_exceeded"}}"#.to_owned()),
    ]);
    let directory = std::env::temp_dir().join(format!("gufo-eval-run-{}", std::process::id()));
    std::fs::create_dir_all(&directory).unwrap();
    let output = directory.join("report.json");
    let options =
        EvalOptions { base_url: base.clone(), questions: 3, greedy: true, output: output.clone() };
    let context = RunContext {
        data: pinned_suite_path(),
        revision: "abc-dirty".into(),
        env: Box::new(|name| match name {
            "OPENAI_API_KEY" => "sk-key".to_owned(),
            "GUFO_EVAL_SERVER_LABEL" => "label".to_owned(),
            _ => String::new(),
        }),
    };
    assert_eq!(execute(&options, &context), 1);

    let report = parse_value(&std::fs::read(&output).unwrap(), Limits::NONE).unwrap();
    let get = |path: &[&str]| -> String {
        let mut value = &report;
        for key in path {
            value = match key.parse::<usize>() {
                Ok(index) => &value.as_array().unwrap()[index],
                Err(_) => value.get(key).unwrap(),
            };
        }
        dump(value, Numbers::Canonical).unwrap()
    };
    assert_eq!(get(&["run", "evaluator_worktree"]), r#""dirty""#);
    assert_eq!(
        get(&["run", "command"]),
        r#""gufo eval --base-url <endpoint> --questions 3 --greedy --output <output>""#
    );
    assert_eq!(get(&["run", "temperature"]), "0");
    assert_eq!(get(&["run", "server"]), r#"{"label":"label","commit":null,"configuration":null}"#);
    assert_eq!(
        get(&["run", "model"]),
        r#"{"id":"fixture-model","owned_by":"me","artifact_id":null,"revision":null}"#
    );
    assert_eq!(
        get(&["summary"]),
        r#"{"total_cases":3,"completed_cases":3,"passed":1,"failed":1,"not_graded":1,"execution_errors":1,"length_finishes":1,"completion_tokens":8}"#
    );
    assert_eq!(
        get(&["cases", "0", "grade"]),
        r#"{"extraction_status":"found","extracted_answer":"B","verdict":"passed"}"#
    );
    assert_eq!(get(&["cases", "1", "response", "content"]), r#""Answer: A <credential>""#);
    assert_eq!(get(&["cases", "1", "response", "redactions"]), "1");
    assert_eq!(get(&["cases", "2", "execution", "status"]), r#""context_rejected""#);
    assert_eq!(get(&["cases", "2", "execution", "error_code"]), r#""context_length_exceeded""#);
    assert_eq!(get(&["cases", "2", "grade", "verdict"]), r#""not_graded""#);

    let bodies = bodies.lock().unwrap();
    assert_eq!(bodies.len(), 3);
    let request = parse_value(bodies[0].as_bytes(), Limits::NONE).unwrap();
    let keys: Vec<&str> =
        request.as_object().unwrap().members().iter().map(|(key, _)| key.as_str()).collect();
    assert_eq!(keys, ["model", "messages", "max_completion_tokens", "stream", "temperature"]);
    std::fs::remove_dir_all(&directory).unwrap();
}

#[test]
fn checks_options_before_requests() {
    let context = RunContext {
        data: pinned_suite_path(),
        revision: "unknown".into(),
        env: Box::new(|_| String::new()),
    };
    let base = EvalOptions { output: PathBuf::from("unused.json"), ..EvalOptions::default() };
    let cases = [
        (EvalOptions { base_url: "ftp://h".into(), ..base.clone() }, 2),
        (EvalOptions { questions: 0, ..base.clone() }, 2),
        (EvalOptions { questions: 76, ..base.clone() }, 2),
        (EvalOptions { output: PathBuf::new(), ..base.clone() }, 2),
    ];
    for (options, code) in cases {
        assert_eq!(execute(&options, &context), code, "{options:?}");
    }
    let missing = RunContext { data: PathBuf::from("/nonexistent.json"), ..context };
    assert_eq!(execute(&base, &missing), 1);
}
