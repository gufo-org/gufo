//! Runs inputs in a release build, without sanitizers, on a thread with the
//! stack of a server handler; prints the time and peak memory of each.
//! `plain <target> <input>...`
const HANDLER_STACK_BYTES: usize = 8 << 20;

fn peak_kib() -> u64 {
    let status = std::fs::read_to_string("/proc/self/status").unwrap();
    let line = status.lines().find(|line| line.starts_with("VmHWM:")).unwrap();
    line.split_whitespace().nth(1).unwrap().parse().unwrap()
}

fn main() {
    let mut args = std::env::args().skip(1);
    let name = args.next().expect("a target name");
    let (_, run) = gufo_fuzz::TARGETS.iter().find(|(target, _)| *target == name).expect("a target");
    let mut failed = false;
    for path in args {
        let input = std::fs::read(&path).expect("read the input");
        let start = std::time::Instant::now();
        let thread = std::thread::Builder::new().stack_size(HANDLER_STACK_BYTES);
        let outcome = thread.spawn(move || run(&input)).expect("start a thread").join();
        failed |= outcome.is_err();
        println!(
            "{} {:.3} s, peak {} MiB: {path}",
            if outcome.is_ok() { "ok" } else { "PANIC" },
            start.elapsed().as_secs_f64(),
            peak_kib() / 1024,
        );
    }
    std::process::exit(i32::from(failed));
}
