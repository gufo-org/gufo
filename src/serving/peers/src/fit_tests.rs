//! The cases of the check before a load, in GiB on a machine with 128.

use crate::fit::{CgroupShortage, Shortage, Step, cgroup_shortage, shortage};
use crate::message::{Message, Peer, Status};
use crate::{Machine, Memory, Need};
use gufo_machine_inventory::CgroupRoom;

const GIB: u64 = 1 << 30;

fn server(name: &str, state: &str, held: u64, need: u64, caches: Option<u64>) -> Peer {
    Peer::from(Status {
        id: name.to_owned(),
        pid: 7,
        version: String::new(),
        kind: "llm".to_owned(),
        model: name.to_owned(),
        state: state.to_owned(),
        held_bytes: held * GIB,
        npu_bytes: 0,
        need_npu_bytes: 0,
        expected_bytes: 50 * GIB,
        need_bytes: need * GIB,
        managed_bytes: 0,
        need_error_bytes: Some(0),
        later_bytes: 0,
        releasable_bytes: caches.map(|caches| caches * GIB),
    })
}

fn ready(name: &str, held: u64, caches: u64) -> Peer {
    server(name, "ready", held, held - caches, Some(caches))
}

/// A model that needs `need`, 30 of it weights and nothing uncertain.
fn own(need: u64) -> Memory {
    Memory {
        need: Some(Need {
            bytes: need * GIB,
            error_bytes: Some(0),
            weight_bytes: 30 * GIB,
            state_bytes: 0,
            managed_bytes: 0,
            npu_bytes: 0,
            host_bytes: 0,
            later_bytes: 0,
        }),
        ..Memory::default()
    }
}

fn with(mut own: Memory, edit: impl FnOnce(&mut Need)) -> Memory {
    edit(own.need.as_mut().unwrap());
    own
}

fn machine(available: u64, gpu_used: u64) -> Machine {
    Machine {
        total_bytes: 128 * GIB,
        available_bytes: available * GIB,
        gpu_used_bytes: gpu_used * GIB,
        gpu_pending_bytes: 0,
        gpu_free_bytes: 124 * GIB - gpu_used * GIB,
        hidden_cache: false,
    }
}

fn check(own: &Memory, machine: &Machine, others: &[Peer]) -> Option<Shortage> {
    shortage("llm", own, machine, others.iter())
}

fn missing(own: &Memory, machine: &Machine, others: &[Peer]) -> u64 {
    check(own, machine, others).map_or(0, |found| found.missing_bytes / GIB)
}

/// A server with `managed` of its weights in managed memory: the kernel counts 2
/// for it, and the same for the machine.
fn managed(state: &str, need: u64, managed: u64) -> Peer {
    let mut peer = server("flash", state, 2, need, Some(0));
    peer.status.managed_bytes = managed * GIB;
    peer
}

#[test]
fn managed_memory_of_another_server_counts_once() {
    // Loaded: it is gone from the available memory already.
    let ready = [managed("ready", 80, 78)];
    let found = check(&own(45), &machine(40, 2), &ready).unwrap();
    assert_eq!(found.missing_bytes, 5 * GIB);
    assert_eq!((found.users[0].held_bytes, found.other_bytes), (80 * GIB, 8 * GIB));
    assert_eq!(found.steps[0], Step::StopOne(vec!["flash (PID 7)".to_owned()]));
    assert_eq!(missing(&own(40), &machine(40, 2), &ready), 0);
    // All of it comes back, not only what the kernel counts.
    assert_eq!(missing(&own(45), &machine(40, 2), &[managed("stopping", 80, 78)]), 0);
    // It loads: nobody knows how much is there, so that part never adds up, with
    // a measured error or without. What the kernel will count does.
    let known = managed("loading", 80, 78);
    let mut guess = known.clone();
    guess.status.need_error_bytes = None;
    for (available, wanted) in [(118, 0), (45, 0), (40, 5)] {
        for peer in [&known, &guess] {
            let found = missing(&own(45), &machine(available, 2), std::slice::from_ref(peer));
            assert_eq!(found, wanted, "{available} available");
        }
    }
    assert_eq!(missing(&own(45), &machine(50, 2), &[managed("loading", 80, 68)]), 5);
}

/// Weights go into managed memory where the driver's limit for the GPU leaves no
/// room for them. That says nothing of the machine's memory.
#[test]
fn managed_weights_are_judged_by_the_memory_of_the_machine() {
    let model = |need: u64, managed: u64| {
        with(own(need), |need| {
            need.managed_bytes = managed * GIB;
        })
    };
    let limited =
        |available, free, used| Machine { gpu_free_bytes: free * GIB, ..machine(available, used) };
    // A limit of 62, and 65 of weights beside 3 on the GPU.
    assert_eq!(check(&model(68, 65), &limited(120, 62, 0), &[]), None);
    // Loaded in part already.
    let partly = Memory { managed_bytes: 60 * GIB, held_bytes: GIB, ..model(68, 65) };
    assert_eq!(check(&partly, &limited(59, 61, 1), &[]), None);
    // The machine has no room for all of it.
    let found = check(&model(68, 65), &limited(60, 62, 0), &[]).unwrap();
    assert_eq!((found.missing_bytes, found.gpu), (8 * GIB, false));
    // It has, but the GPU not for the part beside the weights: 1 is free and
    // 2 come back. Only what the kernel counts for a server helps there.
    let others = [ready("a", 30, 2), managed("ready", 40, 38)];
    let found = check(&model(75, 65), &limited(100, 1, 32), &others).unwrap();
    assert_eq!((found.missing_bytes, found.gpu), (7 * GIB, true));
    assert_eq!(found.steps, [Step::StopOne(vec!["a (PID 7)".to_owned()])]);
    assert!(found.text().contains("about 7.0 GiB more GPU memory than can be made free."));
    // Nor has the GPU for what a request takes later: 3 and 20, and 10 are free.
    let demand = with(model(68, 65), |need| need.later_bytes = 20 * GIB);
    let found = check(&demand, &limited(120, 10, 0), &[]).unwrap();
    assert_eq!((found.missing_bytes, found.gpu), (13 * GIB, true));
    // What it takes on the NPU beside it needs no room there, taken or not.
    let with_npu = with(model(73, 65), |need| need.npu_bytes = 5 * GIB);
    assert_eq!(check(&with_npu, &limited(120, 3, 0), &[]), None);
    let taken = Memory { held_bytes: 5 * GIB, npu_bytes: 5 * GIB, ..with_npu };
    assert_eq!(check(&taken, &limited(115, 3, 0), &[]), None);
    assert_eq!(check(&taken, &limited(115, 1, 0), &[]).unwrap().missing_bytes, 2 * GIB);
    // A need that was never measured is no reason, managed or not.
    let unproven = with(model(68, 65), |need| need.error_bytes = None);
    assert_eq!(check(&unproven, &limited(60, 62, 0), &[]), None);
    assert_eq!(check(&unproven, &limited(100, 1, 32), &others), None);
    // Without managed weights the limit of the GPU is no reason.
    assert_eq!(check(&own(45), &limited(120, 1, 0), &[]), None);
}

/// ZFS gives back most of its cache, which the available memory leaves out.
#[test]
fn a_machine_with_a_hidden_file_cache_is_never_judged() {
    let hidden = Machine { hidden_cache: true, ..machine(10, 0) };
    assert_eq!(missing(&own(45), &machine(10, 0), &[]), 35);
    assert_eq!(check(&own(45), &hidden, &[]), None);
}

#[test]
fn a_model_that_loads_on_demand_counts_with_the_peak_of_a_request() {
    let demand = with(own(1), |need| need.later_bytes = 44 * GIB);
    assert_eq!(missing(&demand, &machine(45, 0), &[]), 0);
    let found = check(&demand, &machine(40, 0), &[]).unwrap();
    assert_eq!((found.need_bytes, found.missing_bytes), (45 * GIB, 5 * GIB));

    // One that is ready and idle still takes it, one that has it does not.
    let mut idle = server("video", "ready", 1, 1, Some(0));
    assert_eq!(missing(&own(60), &machine(70, 1), &[idle.clone()]), 0);
    idle.status.later_bytes = 44 * GIB;
    let found = check(&own(60), &machine(70, 1), &[idle.clone()]).unwrap();
    assert_eq!(found.missing_bytes, 34 * GIB);
    assert!(found.text().contains("video (PID 7) 1.0 GiB and 44.0 GiB more for a request"));
    idle.status.held_bytes = 45 * GIB;
    assert_eq!(missing(&own(60), &machine(70, 45), &[idle.clone()]), 0);

    // Silent, or without an error: nothing relies on it.
    idle.status.held_bytes = GIB;
    idle.status.need_error_bytes = None;
    assert_eq!(missing(&own(60), &machine(70, 1), &[idle.clone()]), 0);
    idle.status.need_error_bytes = Some(0);
    idle.responding = false;
    assert_eq!(missing(&own(60), &machine(70, 1), &[idle]), 0);

    // One that needs nothing before the first request told its need as well:
    // when it ends, it gives back what it holds.
    let mut ends = server("video", "stopping", 30, 0, Some(0));
    assert_eq!(missing(&own(60), &machine(10, 30), &[ends.clone()]), 0);
    ends.status.later_bytes = 44 * GIB;
    assert_eq!(missing(&own(60), &machine(10, 30), &[ends]), 20);
}

/// NPU memory is held like the rest, and the kernel does not count it for the GPU.
#[test]
fn npu_memory_is_not_taken_for_gpu_memory() {
    // 20 GiB of the GPU belong to somebody else and could come back.
    let mut speech = server("speech", "ready", 5, 5, Some(0));
    assert_eq!(missing(&own(60), &machine(30, 25), &[speech.clone()]), 10);
    speech.status.npu_bytes = 5 * GIB;
    speech.status.need_npu_bytes = 5 * GIB;
    // A version that does not know NPU memory comes to the same.
    let told = speech.status.json().replace("npu_bytes", "unknown");
    let Ok(Message::Status(old)) = crate::message::read(told.as_bytes(), false) else {
        panic!("{told}");
    };
    assert_eq!((old.status.held_bytes, old.status.managed_bytes), (0, 5 * GIB));
    assert_eq!(missing(&own(60), &machine(30, 20), &[old]), 10);
    assert_eq!(missing(&own(60), &machine(30, 20), &[speech.clone()]), 10);
    // The same for this server.
    let half = Memory { held_bytes: 5 * GIB, npu_bytes: 5 * GIB, ..own(65) };
    assert_eq!(missing(&half, &machine(30, 20), &[]), 10);
    // While it loads, nobody can tell how much of the rest it took already.
    speech.status.state = "loading".to_owned();
    speech.status.held_bytes = 2 * GIB;
    speech.status.npu_bytes = 2 * GIB;
    assert_eq!(missing(&own(60), &machine(30, 20), &[speech]), 10);
}

/// What is missing, 0 for silence.
#[test]
fn the_rule() {
    let unproven = with(own(90), |need| need.error_bytes = None);
    let loaded = Memory { held_bytes: 30 * GIB, ..own(45) };
    let fallen = Memory { managed_bytes: 20 * GIB, held_bytes: 10 * GIB, ..own(45) };
    let loading = |held, need| server("a", "loading", held, need, Some(0));
    let silent = Peer { responding: false, ..loading(10, 80) };
    let mut guess = loading(10, 80);
    guess.status.need_error_bytes = None;
    let cases = [
        ("alone, fits", own(45), machine(120, 0), vec![], 0),
        ("alone, fits exactly", own(120), machine(120, 0), vec![], 0),
        ("alone, too large", own(130), machine(120, 0), vec![], 10),
        ("1 is reason enough", own(120), machine(119, 0), vec![], 1),
        ("no need announced", Memory::default(), machine(1, 0), vec![], 0),
        ("the need was never measured", unproven, machine(1, 0), vec![], 0),
        ("beside a server", own(45), machine(40, 80), vec![ready("a", 80, 0)], 5),
        ("its cache makes the room", own(45), machine(40, 80), vec![ready("a", 80, 5)], 0),
        ("its cache is not enough", own(45), machine(40, 80), vec![ready("a", 80, 3)], 2),
        (
            "both caches count",
            own(45),
            machine(35, 85),
            vec![ready("a", 80, 5), ready("b", 5, 5)],
            0,
        ),
        ("another one still loads", own(45), machine(110, 10), vec![loading(10, 80)], 5),
        ("another one began to load", own(45), machine(120, 0), vec![loading(0, 82)], 7),
        ("both fit", own(45), machine(120, 0), vec![loading(0, 60)], 0),
        ("its need was never measured", own(45), machine(110, 10), vec![guess], 0),
        ("it is stopped", own(45), machine(110, 10), vec![silent], 0),
        ("it took more since it told", own(45), machine(80, 40), vec![loading(10, 80)], 5),
        ("it ends", own(45), machine(40, 80), vec![server("a", "stopping", 80, 80, Some(0))], 0),
        (
            "it ends, its cache apart",
            own(45),
            machine(40, 80),
            vec![server("a", "stopping", 3, 3, Some(2)), ready("b", 77, 0)],
            0,
        ),
        (
            "it ends, need unknown",
            own(45),
            machine(40, 3),
            vec![server("a", "stopping", 3, 0, Some(0))],
            0,
        ),
        ("an older version", own(45), machine(40, 80), vec![server("a", "ready", 80, 0, None)], 0),
        ("GPU memory of nobody known", own(45), machine(40, 80), vec![], 0),
        ("some of it", own(45), machine(38, 82), vec![ready("a", 80, 0)], 5),
        (
            "this load went on in managed memory",
            fallen,
            machine(10, 90),
            vec![ready("a", 80, 0)],
            5,
        ),
        ("this load went on", loaded, machine(10, 110), vec![ready("a", 80, 0)], 5),
    ];
    for (name, own, machine, others, wanted) in cases {
        assert_eq!(missing(&own, &machine, &others), wanted, "{name}");
    }
}

/// The needs may be off together by the reserve before that hides a shortage.
#[test]
fn an_uncertain_need_raises_the_threshold() {
    let off = |need: u64, error: u64| with(own(need), |own| own.error_bytes = Some(error * GIB));
    assert_eq!(missing(&off(125, 4), &machine(120, 0), &[]), 5);
    assert_eq!(missing(&off(125, 9), &machine(120, 0), &[]), 5);
    assert_eq!(missing(&off(125, 10), &machine(120, 0), &[]), 0);
    // That of the other load counts as well, and only while it is counted.
    let mut other = server("a", "loading", 0, 80, Some(0));
    other.status.need_error_bytes = Some(6 * GIB);
    assert_eq!(missing(&off(45, 3), &machine(120, 0), &[other.clone()]), 5);
    assert_eq!(missing(&off(45, 4), &machine(120, 0), &[other.clone()]), 0);
    other.status.state = "ready".to_owned();
    other.status.held_bytes = 80 * GIB;
    assert_eq!(missing(&off(45, 4), &machine(40, 80), &[other]), 5);
    // A byte short of the least.
    let mut almost = machine(119, 0);
    almost.available_bytes += 1;
    assert_eq!(check(&own(120), &almost, &[]), None);
}

#[test]
fn only_steps_that_make_enough_room_are_named() {
    let steps = |own: &Memory, machine: &Machine, others: &[Peer]| {
        check(own, machine, others).unwrap().steps
    };
    let one = |names: &[&str]| {
        Step::StopOne(names.iter().map(|name| format!("{name} (PID 7)")).collect())
    };
    let large = with(own(60), |need| need.weight_bytes = 0);
    // 20 missing: the cache of b is counted already.
    let servers = [ready("a", 40, 0), ready("b", 24, 6), ready("c", 20, 0)];
    assert_eq!(steps(&large, &machine(34, 84), &servers), [one(&["a", "c"])]);
    // None is enough alone, then not even all: 45 missing, 44 held.
    let servers = [ready("a", 12, 0), ready("b", 14, 0), ready("c", 18, 0)];
    assert_eq!(steps(&large, &machine(40, 44), &servers), [Step::StopSeveral]);
    let huge = with(own(85), |need| need.weight_bytes = 0);
    assert_eq!(steps(&huge, &machine(40, 44), &servers), []);
    // One that loads frees what it holds and what it would still take.
    let loading = [server("a", "loading", 2, 90, Some(0))];
    assert_eq!(steps(&large, &machine(118, 2), &loading), [one(&["a"])]);
    // Half of the state or of the weights has to be enough.
    let state = |bytes| with(large, |need| need.state_bytes = bytes * GIB);
    assert_eq!(steps(&state(40), &machine(40, 0), &[]), [Step::SmallerContext]);
    assert_eq!(steps(&state(39), &machine(40, 0), &[]), []);
    let weights = |bytes| with(large, |need| need.weight_bytes = bytes * GIB);
    assert_eq!(steps(&weights(40), &machine(40, 0), &[]), [Step::SmallerFile]);
    assert_eq!(steps(&weights(39), &machine(40, 0), &[]), []);
    // Only `gufo serve llm` has the option in this sense.
    let speech = shortage("tts", &state(40), &machine(40, 0), [].iter()).unwrap();
    assert_eq!(speech.steps, []);
}

#[test]
fn the_text_names_what_is_missing_who_has_it_and_what_helps() {
    let own = with(own(45), |need| need.weight_bytes = 38 * GIB);
    let others = [server("flash", "loading", 10, 82, Some(0)), ready("ears", 7, 1)];
    let text = check(&own, &machine(103, 17), &others).unwrap().text();
    assert_eq!(
        text,
        "Not enough memory for this model: it needs 45.0 GiB, about 13.0 GiB more than can be \
         made free. The load goes on, but it may fail or the machine may run out of memory. Memory in use: flash \
         (PID 7) 10.0 GiB and 72.0 GiB more as it loads, ears (PID 7) 7.0 GiB, the system and \
         other programs 8.0 GiB. To make room, stop flash (PID 7), or choose a model file at \
         least 13.0 GiB smaller."
    );
    let none = Machine { total_bytes: 40 * GIB, ..machine(40, 0) };
    let own = with(own, |need| (need.bytes, need.weight_bytes) = (60 * GIB, 0));
    assert_eq!(
        check(&own, &none, &[]).unwrap().text(),
        "Not enough memory for this model: it needs 60.0 GiB, about 20.0 GiB more than can be \
         made free. The load goes on, but it may fail or the machine may run out of memory."
    );
}

/// Another server books 50 of its 60 GiB in one step and takes the pages slowly.
/// It told nothing of it yet. The same is missing at every moment.
#[test]
fn memory_booked_without_pages_does_not_come_back() {
    let loading = [server("nemo", "loading", 0, 60, Some(0))];
    let at =
        |pages: u64| Machine { gpu_pending_bytes: (50 - pages) * GIB, ..machine(120 - pages, 50) };
    for pages in [0, 10, 25, 40, 50] {
        assert_eq!(missing(&own(80), &at(pages), &loading), 20, "{pages} GiB have pages");
        assert_eq!(missing(&own(60), &at(pages), &loading), 0, "{pages} GiB have pages");
    }
    // The same for a request of a model that loads on demand.
    let mut demand = server("video", "ready", 0, 1, Some(0));
    demand.status.later_bytes = 59 * GIB;
    assert_eq!(missing(&own(80), &at(10), &[demand]), 20);
    // Two of them, 25 and 25 GiB booked.
    let two = ["a", "b"].map(|name| server(name, "loading", 0, 30, Some(0)));
    assert_eq!(missing(&own(80), &at(10), &two), 20);
    // Booked for good without pages of its own, and nobody loads, or too little
    // to be the reason: it stays with what could come back.
    assert_eq!(missing(&own(80), &at(10), &[ready("nemo", 0, 0)]), 0);
    assert_eq!(missing(&own(80), &at(0), &[server("asr", "loading", 0, 4, Some(0))]), 0);
}

/// Memory that is booked for good without pages could come back, except for what
/// a loading server may have booked. What that one needs on the NPU is no reason.
#[test]
fn what_is_to_come_on_the_npu_books_no_gpu_memory() {
    let at = Machine { gpu_pending_bytes: 30 * GIB, ..machine(90, 30) };
    let mut speech = server("speech", "loading", 0, 5, Some(0));
    speech.status.need_npu_bytes = 5 * GIB;
    assert_eq!(missing(&own(120), &at, &[speech.clone()]), 0);
    // 10 GiB on the GPU beside it, and 2 GiB of the NPU memory are taken.
    speech.status.need_bytes = 15 * GIB;
    (speech.status.held_bytes, speech.status.npu_bytes) = (2 * GIB, 2 * GIB);
    assert_eq!(missing(&own(120), &at, &[speech]), 20);
}

fn hosted(host: u64) -> Need {
    Need { host_bytes: host * GIB, ..own(100).need.unwrap() }
}

fn room(free: f64) -> CgroupRoom {
    CgroupRoom { limit_bytes: 48 * GIB, room_bytes: (free * GIB as f64) as u64 }
}

#[test]
fn host_memory_must_fit_below_the_limit_of_the_cgroup() {
    let need = hosted(40);
    for free in [41.0, 40.0, 39.5] {
        assert_eq!(cgroup_shortage(&need, room(free)), None, "{free}");
    }
    let found = cgroup_shortage(&need, room(39.0)).unwrap();
    assert_eq!(found.missing_bytes, GIB);
    let found = cgroup_shortage(&need, room(30.0)).unwrap();
    assert_eq!(
        found,
        CgroupShortage { charged_bytes: 40 * GIB, limit_bytes: 48 * GIB, missing_bytes: 10 * GIB }
    );
}

#[test]
fn host_managed_and_npu_memory_count_against_the_cgroup() {
    assert_eq!(cgroup_shortage(&hosted(0), room(1.0)), None);
    let managed = Need { managed_bytes: 40 * GIB, ..hosted(0) };
    let found = cgroup_shortage(&managed, room(30.0)).unwrap();
    assert_eq!((found.charged_bytes, found.missing_bytes), (40 * GIB, 10 * GIB));
    let all = Need { managed_bytes: 20 * GIB, npu_bytes: 5 * GIB, ..hosted(15) };
    assert_eq!(cgroup_shortage(&all, room(30.0)), Some(found));
    let both = Need { npu_bytes: 10 * GIB, ..hosted(30) };
    let found = cgroup_shortage(&both, room(36.5)).unwrap();
    assert_eq!(found.charged_bytes, 40 * GIB);
    assert_eq!(found.missing_bytes, 3 * GIB + GIB / 2);
    assert_eq!(cgroup_shortage(&Need { npu_bytes: 0, ..both }, room(36.5)), None);
}

#[test]
fn what_a_request_takes_counts_against_the_cgroup_only_on_the_npu() {
    let media = Need { npu_bytes: 10 * GIB, later_bytes: 5 * GIB, ..hosted(0) };
    let found = cgroup_shortage(&media, room(12.0)).unwrap();
    assert_eq!((found.charged_bytes, found.missing_bytes), (15 * GIB, 3 * GIB));
    assert_eq!(cgroup_shortage(&media, room(15.0)), None);
    // An image or video model takes it on the GPU.
    let on_gpu = Need { later_bytes: 50 * GIB, ..hosted(10) };
    assert_eq!(cgroup_shortage(&on_gpu, room(12.0)), None);
}

#[test]
fn a_need_without_an_error_says_nothing_of_the_cgroup() {
    assert_eq!(cgroup_shortage(&Need { error_bytes: None, ..hosted(40) }, room(1.0)), None);
    // The error is a gate and not a size.
    let found = cgroup_shortage(&Need { error_bytes: Some(6 * GIB), ..hosted(40) }, room(39.0));
    assert_eq!(found.map(|found| found.missing_bytes), Some(GIB));
}

#[test]
fn the_cgroup_text_names_the_limit_and_the_step() {
    let found = CgroupShortage {
        charged_bytes: 297 * GIB / 10,
        limit_bytes: 24 * GIB,
        missing_bytes: 6 * GIB,
    };
    assert_eq!(
        found.text(),
        "Not enough memory for this model below the memory limit of this process's cgroup: \
         29.7 GiB of what it needs counts against the limit of 24.0 GiB, about 6.0 GiB more \
         than is free below it. The load goes on, but the kernel may end the server. To make \
         room, raise that limit by at least 6.0 GiB."
    );
}
