use super::*;
use crate::text::run::Answer;
use crate::text::run::tests::Fake;

fn timed(prompt_tokens: usize, completion_tokens: usize, ms: f64) -> Answer {
    Answer { prompt_tokens, completion_tokens, prefill_ms: ms, decode_ms: ms, ..Answer::default() }
}

fn table(fake: &mut Fake, workload: &Workload, adapted: bool) -> (Result<(), Vec<u8>>, String) {
    let mut text = Vec::new();
    let ended = measure(fake, b"fake", workload, adapted, &mut |part| text.extend(part));
    (ended, String::from_utf8(text).unwrap())
}

const HEAD: &str = "\
| model |               test |                   t/s |
| ----- | ------------------ | --------------------- |
";

fn workload(prompts: &[usize], generations: &[usize], repetitions: usize) -> Workload {
    Workload {
        prompts: prompts.to_vec(),
        generations: generations.to_vec(),
        depths: vec![0],
        repetitions,
        prefill_unit: 512,
    }
}

/// The runs a fake was asked for: the prompt's length, the tokens to generate
/// and what each did with the prompt cache.
fn runs(fake: &Fake) -> Vec<String> {
    fake.calls.borrow().iter().filter(|call| call.starts_with("measure")).cloned().collect()
}

#[test]
fn a_prompt_has_the_tokens_asked_for() {
    // The fake counts bytes, so the text is one prefix.
    let fake = Fake::default();
    let long = prompt_of(&fake, 32768).unwrap();
    assert_eq!(long.len(), 32768);
    let phrase = b" the quick brown fox jumps over the lazy dog";
    assert!(long.iter().zip(phrase.iter().cycle()).all(|(a, b)| a == b));
    // Few counts, as each tokenizes the whole prefix.
    assert!(fake.calls.borrow().len() < 80);
    assert_eq!(prompt_of(&fake, 1).unwrap(), b" ");
    assert_eq!(prompt_of(&fake, 0).unwrap(), b"");
}

#[test]
fn rows_have_the_mean_and_deviation_of_the_timed_runs() {
    // The first pass of each test is not timed.
    let times = [90.0, 10.0, 1.0, 4.0];
    let mut answers: Vec<_> = times.iter().map(|&ms| timed(2, 1, ms)).collect();
    answers.extend(times.iter().map(|&ms| timed(16, 3, ms)));
    let mut fake = Fake { answers, ..Fake::default() };
    let rows = "\
| fake  |                pp2 |       900.00 \u{b1} 964.37 |
| fake  |                tg3 |       900.00 \u{b1} 964.37 |
";
    let done = table(&mut fake, &workload(&[2], &[3], 3), true);
    assert_eq!(done, (Ok(()), format!("{HEAD}{rows}")));
    let (prefill, decode) = ("measure 2 1", "measure 16 3");
    assert_eq!(runs(&fake), [[prefill; 4], [decode; 4]].concat());

    // One token has no decode time.
    for (adapted, rate) in [(false, "0"), (true, "n/a")] {
        let mut fake = Fake { answers: vec![timed(16, 1, 1.0); 2], ..Fake::default() };
        let row = format!("| fake  | {:>18} | {rate:>21} |\n", "tg1");
        let done = table(&mut fake, &workload(&[], &[1], 0), adapted);
        assert_eq!(done, (Ok(()), format!("{HEAD}{row}")));
    }
    let done = table(&mut Fake::default(), &workload(&[], &[], 1), false);
    assert_eq!(done, (Ok(()), HEAD.into()));
}

#[test]
fn each_depth_continues_a_context_from_the_prompt_cache() {
    let held = |cached_prompt_tokens, prompt_tokens, completion_tokens| Answer {
        cached_prompt_tokens,
        ..timed(prompt_tokens, completion_tokens, 2.0)
    };
    let depths = Workload { depths: vec![1000], ..workload(&[4], &[5], 1) };
    let run = |cached| {
        let prefill = [held(0, 1000, 1), held(cached, 1004, 1)];
        let decode = [held(cached, 1000, 1), held(cached, 1000, 5)];
        let answers = [prefill.clone(), prefill, decode.clone(), decode].concat();
        let mut fake = Fake { answers, ..Fake::default() };
        let (ended, text) = table(&mut fake, &depths, true);
        (ended, text, runs(&fake))
    };
    let (ended, text, asked) = run(1000);
    let rows = "\
| fake  |        pp4 @ d1000 |        2000.00 \u{b1} 0.00 |
| fake  |        tg5 @ d1000 |        2000.00 \u{b1} 0.00 |
";
    assert_eq!((ended, text), (Ok(()), format!("{HEAD}{rows}")));
    let context = "measure 1000 1 reused captured";
    let (prefill, decode) = ("measure 1004 1 reused", "measure 1000 5 reused");
    let passes = [context, prefill, context, prefill, context, decode, context, decode];
    assert_eq!(asked, passes);
    // One prefill unit may be missing, no more.
    assert_eq!(run(488).0, Ok(()));
    for cached in [487, 0] {
        let (ended, text, _) = run(cached);
        let expected =
            format!("benchmark needs 1000 tokens of context, but the prompt cache held {cached}");
        assert_eq!((ended, &text[..]), (Err(expected.into()), HEAD));
    }
}

#[test]
fn an_adapted_run_must_have_the_length_asked_for() {
    let workload = workload(&[], &[16], 1);
    let mut fake = Fake { answers: vec![timed(16, 7, 1.0)], ..Fake::default() };
    let (ended, text) = table(&mut fake, &workload, true);
    let expected = "benchmark requested 16 prompt and 16 generated tokens, ran 16 and 7";
    assert_eq!((ended, &text[..]), (Err(expected.into()), HEAD));
    let mut fake = Fake { answers: vec![timed(16, 7, 1.0); 2], ..Fake::default() };
    assert!(table(&mut fake, &workload, false).0.is_ok());
}

#[test]
fn one_workload_drops_the_default_of_the_other() {
    let created = |n_prompt: Option<Vec<u64>>, n_gen: Option<Vec<u64>>| {
        let mut fake = Fake::default();
        let request = Request { n_prompt, n_gen, ..Request::default() };
        let checked = check(&mut fake, &request);
        (checked.is_ok(), fake.calls.take())
    };
    assert_eq!(created(None, None), (true, vec!["create None None".into()]));
    assert_eq!(created(Some(vec![1]), None), (true, vec!["create Some([1]) Some([])".into()]));
    assert_eq!(created(None, Some(vec![2])), (true, vec!["create Some([]) Some([2])".into()]));
    assert_eq!(created(Some(vec![]), None), (false, vec![]));
    let mut fake = Fake::default();
    let none = Request { repetitions: Some(0), ..Request::default() };
    assert_eq!(run(Fake::default(), &none), (2, true));
    let validate =
        Request { n_prompt: Some(vec![]), validate_prefill: Some(8), ..Request::default() };
    assert!(check(&mut fake, &validate).is_ok());
    assert_eq!(run(fake, &Request::default()), (2, false));
}
