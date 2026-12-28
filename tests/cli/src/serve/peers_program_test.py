#!/usr/bin/env python3
"""How `gufo serve` processes find each other (src/serving/peers).

Real servers with models that need no weights (services_program.cpp) start,
end, are killed and are stopped, each scenario with a data directory of its
own. The protocol itself is tested in the crate.

Usage: peers_program_test.py <program>
"""

from concurrent.futures import ThreadPoolExecutor
import contextlib
import fcntl
import json
import os
from pathlib import Path
import re
import signal
import socket
import sys
import tempfile
import time

from services_program_test import Server

BEAT_MS = 300
LIMIT = 30
NODE = "Not enough memory for this model:"
CGROUP = ("Not enough memory for this model below the memory limit of this "
          "process's cgroup: ")


class Bus:
    """The servers of one data directory."""

    def __init__(self, program, root):
        self.program = program
        self.root = root
        self.directory = Path(root, "gufo", "peers")
        boot = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
        self.socket = self.directory / f"bus-{boot}.sock"
        for model in ("model", "waits"):
            Path(root, model).mkdir()

    def start(self, name, model="model", **environment):
        server = Server(
            self.program, "rerank", self.root, "--served-model-name", name,
            model=model, environment={"XDG_DATA_HOME": self.root,
                                      "GUFO_TEST_PEERS_BEAT_MS": str(BEAT_MS),
                                      **environment})
        server.name = name
        return server

    def ask(self):
        """What the host tells."""
        with contextlib.closing(socket.socket(socket.AF_UNIX)) as client:
            client.settimeout(1)
            client.connect(str(self.socket))
            return json.loads(client.makefile().readline())

    def read(self):
        """What the host tells: its ID, and state and PID by name."""
        line = self.ask()
        members = [(member["status"], member["responding"])
                   for member in line["members"]]
        host = next(status["model"] for status, _ in members
                    if status["id"] == line["host"])
        return host, {
            status["model"]: status["state"] if responding else "silent"
            for status, responding in members}

    def until_need(self, name):
        """Waits until the bus has the need of the server `name`."""
        deadline = time.monotonic() + LIMIT
        while time.monotonic() < deadline:
            with contextlib.suppress(OSError, ValueError):
                if any(member["status"]["model"] == name
                       and member["status"]["need_bytes"]
                       for member in self.ask()["members"]):
                    return
            time.sleep(0.005)
        raise AssertionError(f"no need of {name}")

    def until(self, servers, state="ready", **other):
        """Waits until exactly `servers` are there; the host's name."""
        wanted = {server.name: state for server in servers} | other
        found = None
        deadline = time.monotonic() + LIMIT
        while time.monotonic() < deadline:
            with contextlib.suppress(OSError, ValueError, StopIteration):
                host, found = self.read()
                if found == wanted:
                    return host
            time.sleep(0.005)
        raise AssertionError(f"{found} instead of {wanted}")


def events(server, *names):
    """The names in the server's log lines of these events, in order."""
    return [found[1] for line in list(server.lines) if (
        found := re.search(rf"event=(?:{'|'.join(names)}) .*?model=(\S+)", line))]


def kill(server):
    server.process.kill()
    server.process.wait()


def split(servers, host):
    """The host and the others."""
    return (next(server for server in servers if server.name == host),
            [server for server in servers if server.name != host])


def end(*servers):
    for server in servers:
        text = server.end()
        assert text.startswith("exit=0\n"), text


def three(bus):
    """Three servers see each other; one is killed, one ends."""
    a = bus.start("a")
    bus.until([a])
    assert not any("peer" in line for line in a.lines), a.lines
    b = bus.start("b")
    c = bus.start("c")
    bus.until([a, b, c])
    for server in (a, b, c):
        for other in {"a", "b", "c"} - {server.name}:
            server.wait(f"event=peer_joined kind=rerank model={other} ")
    kill(c)
    for server in (a, b):
        server.wait("event=peer_left kind=rerank model=c ")
    # The host ends in the normal way.
    end(a)
    b.wait("event=peer_left kind=rerank model=a ")
    assert bus.until([b]) == "b"
    end(b)


def killed_host(bus):
    """The host is killed, and the next one as soon as it hosts. Nobody sees
    another one leave who is still there."""
    servers = [bus.start(name) for name in "abcde"]
    host = bus.until(servers)
    first, servers = split(servers, host)
    for server in servers:
        while len(events(server, "peer_joined")) < 4:
            time.sleep(0.001)
    kill(first)
    deadline = time.monotonic() + LIMIT
    while True:
        with contextlib.suppress(OSError, ValueError):
            host, _ = bus.read()
            if host != first.name:
                break
        assert time.monotonic() < deadline
    second, servers = split(servers, host)
    kill(second)
    bus.until(servers)
    for server in servers:
        server.wait(f"event=peer_left kind=rerank model={second.name} ")
        gone = events(server, "peer_left")
        assert sorted(gone) == sorted([first.name, second.name]), server.lines
        assert len(events(server, "peer_joined")) == 4, server.lines
        assert not any("peers_unavailable" in line for line in server.lines)
    end(*servers)


def stopped_host(bus):
    """A host that is stopped keeps its place; the others wait for it."""
    servers = [bus.start(name) for name in "abc"]
    host, others = split(servers, bus.until(servers))
    os.kill(host.process.pid, signal.SIGSTOP)
    for server in others:
        server.wait("event=peers_silent")
        server.listening()
        assert server.post("answer").startswith("200 ")
    # One who comes now is alone as well, and serves.
    late = bus.start("late")
    late.listening()
    assert late.post("answer").startswith("200 ")
    late.wait("event=peers_silent")
    os.kill(host.process.pid, signal.SIGCONT)
    for server in others:
        server.wait("event=peers_back")
    assert bus.until([*servers, late]) == host.name
    # Killed while it is stopped, it is replaced.
    os.kill(host.process.pid, signal.SIGSTOP)
    late.wait("event=peer_joined")
    kill(host)
    assert bus.until([*others, late]) != host.name
    end(*others, late)


def stopped_member(bus):
    """A member that is stopped stays, as one that does not respond."""
    servers = [bus.start(name) for name in "abc"]
    host, (member, other) = split(servers, bus.until(servers))
    os.kill(member.process.pid, signal.SIGSTOP)
    bus.until([host, other], **{member.name: "silent"})
    silent = f"event=peer_changed kind=rerank model={member.name} state=not_responding "
    for server in (host, other):
        server.wait(silent)
    os.kill(member.process.pid, signal.SIGCONT)
    assert bus.until(servers) == host.name
    for server in (host, other):
        assert not events(server, "peer_left"), server.lines
    # A stopped one that is killed is gone at once.
    os.kill(member.process.pid, signal.SIGSTOP)
    bus.until([host, other], **{member.name: "silent"})
    kill(member)
    other.wait(f"event=peer_left kind=rerank model={member.name} ")
    end(host, other)


def loading(bus):
    """A server is there from the start of its load."""
    a = bus.start("a", model="waits")
    bus.until([], a="loading")
    b = bus.start("b")
    b.wait("event=peer_joined kind=rerank model=a state=loading ")
    bus.until([b], a="loading")
    Path(bus.root, "waits", "go").touch()
    b.wait("event=peer_changed kind=rerank model=a state=ready ")
    bus.until([a, b])
    end(b, a)


def too_large(bus):
    """A server warns before it loads what does not fit beside one that is
    still loading, and loads it. With room it says nothing."""
    machine = {"GUFO_TEST_PEERS_AVAILABLE_GIB": "120"}
    Path(bus.root, "waits", "need").write_text("80")
    for model, need in (("waits-huge", "130"), ("waits-placed", "125 125"),
                        ("waits-large", "60"), ("small", "30")):
        Path(bus.root, model).mkdir()
        Path(bus.root, model, "need").write_text(need)
    # Alone, only the model's own word starts the check.
    huge = bus.start("huge", model="waits-huge", **machine)
    huge.wait("it needs 130.0 GiB, about 10.0 GiB more than can be made free.")
    kill(huge)
    placed = bus.start("placed", model="waits-placed", **machine)
    placed.wait("it needs 125.0 GiB, about 5.0 GiB more than can be made free.")
    kill(placed)
    # The same with a file cache that the available memory leaves out: silent.
    hidden = bus.start("hidden", model="waits-placed",
                       GUFO_TEST_PEERS_HIDDEN_CACHE="1", **machine)
    bus.until([], hidden="loading")
    Path(bus.root, "waits-placed", "go").touch()
    hidden.listening()
    assert not any("Not enough" in line for line in hidden.lines), hidden.lines
    end(hidden)
    a = bus.start("a", model="waits", **machine)
    bus.until([], a="loading")
    fits = bus.start("fits", model="small", **machine)
    bus.until([fits], a="loading")
    b = bus.start("b", model="waits-large", **machine)
    b.wait("Not enough memory for this model: it needs 60.0 GiB, about 20.0 "
           "GiB more than can be made free.")
    b.wait(f"a (PID {a.process.pid}) 0.0 GiB and 80.0 GiB more as it loads")
    Path(bus.root, "waits-large", "go").touch()
    bus.until([b, fits], a="loading")
    b.listening()
    assert b.post("answer").startswith("200 ")
    Path(bus.root, "waits", "go").touch()
    bus.until([a, b, fits])
    end(b, fits, a)
    for server in (a, fits):
        assert not any("Not enough" in line for line in server.lines), (
            server.lines)
    assert sum(NODE in line for line in b.lines) == 1, b.lines


def cgroup_limit(bus):
    """A server warns before it loads what does not fit below the memory limit
    of its cgroup, with or without a bus, and then loads it. The node check
    is its own."""
    machine = {"GUFO_TEST_PEERS_AVAILABLE_GIB": "120"}

    def cgroup(limit):
        """A cgroup of `limit` GiB that holds 2, with no swap."""
        tree = Path(bus.root, f"cgroup-{limit}")
        group = tree / "sys/fs/cgroup/a"
        group.mkdir(parents=True, exist_ok=True)
        Path(tree, "proc/self").mkdir(parents=True, exist_ok=True)
        Path(tree, "proc/self/cgroup").write_text("0::/a\n")
        Path(tree, "proc/meminfo").write_text("SwapTotal: 0 kB\n")
        (group / "memory.max").write_text(str(limit << 30))
        (group / "memory.current").write_text(str(2 << 30))
        (group / "memory.stat").write_text(
            "active_file 0\ninactive_file 0\nslab_reclaimable 0\n")
        return {"GUFO_TEST_PEERS_CGROUP_ROOT": str(tree)}

    def alone(label, need, limit):
        """A server of its own bus, with a model of `need` that loads on."""
        root = Path(bus.root, label)
        root.mkdir()
        own = Bus(bus.program, str(root))
        Path(root, "waits-model").mkdir()
        Path(root, "waits-model", "need").write_text(need)
        return own, own.start(label, model="waits-model", **machine,
                              **cgroup(limit))

    limited = (
        f"{CGROUP}40.0 GiB of what it needs counts against the limit of "
        "32.0 GiB, about 10.0 GiB more than is free below it.")
    _, short = alone("short", "45 0 0 40", 32)
    short.wait(limited)
    assert not any(NODE in line for line in short.lines), short.lines
    kill(short)
    _, managed = alone("managed", "45 40", 32)
    managed.wait(limited)
    assert not any(NODE in line for line in managed.lines), managed.lines
    kill(managed)
    _, both = alone("both", "130 0 0 40", 32)
    both.wait("it needs 170.0 GiB, about 50.0 GiB more than can be made free.")
    lines = list(both.lines)
    first, second = (next(number for number, line in enumerate(lines)
                          if text in line) for text in (limited, NODE))
    assert first < second, lines
    kill(both)
    own, roomy = alone("roomy", "45 0 0 40", 64)
    own.until_need("roomy")
    assert not any("Not enough" in line for line in roomy.lines), roomy.lines
    kill(roomy)
    # No bus forms where the data directory is a file; the check does not
    # need it.
    root = Path(bus.root, "nobus")
    Path(root, "waits-model").mkdir(parents=True)
    Path(root, "waits-model", "need").write_text("45 0 0 40")
    Path(root, "gufo").write_text("")
    server = Bus(bus.program, str(root)).start(
        "nobus", model="waits-model", **machine, **cgroup(32))
    server.wait(limited)
    server.wait("event=peers_unavailable")
    kill(server)


def loads_on_demand(bus):
    """A model that takes nothing before its first request is ready at once. It
    warns all the same, and the next server counts what it will take."""
    machine = {"GUFO_TEST_PEERS_AVAILABLE_GIB": "120"}
    for model, need in (("huge", "0 0 130"), ("video", "0 0 80"),
                        ("waits-large", "60")):
        Path(bus.root, model).mkdir()
        Path(bus.root, model, "need").write_text(need)
    huge = bus.start("huge", model="huge", **machine)
    huge.wait("it needs 130.0 GiB, about 10.0 GiB more than can be made free.")
    huge.listening()
    end(huge)
    assert sum(NODE in line for line in huge.lines) == 1, huge.lines
    video = bus.start("video", model="video", **machine)
    bus.until([video])
    large = bus.start("large", model="waits-large", **machine)
    large.wait("it needs 60.0 GiB, about 20.0 GiB more than can be made free.")
    large.wait(f"video (PID {video.process.pid}) 0.0 GiB and 80.0 GiB more "
               "for a request")
    Path(bus.root, "waits-large", "go").touch()
    bus.until([video, large])
    end(large, video)
    assert not any("Not enough" in line for line in video.lines), video.lines


def at_once(bus):
    """Servers that start at the same moment find each other, also beside
    what killed ones left."""
    for _ in range(4):
        servers = [bus.start(name) for name in "abcd"]
        bus.until(servers)
        for server in servers:
            kill(server)
        assert bus.socket.exists()


def replaced_socket(bus):
    """A host whose socket became another file binds again, even if that file
    got the same inode number."""
    servers = [bus.start(name) for name in "ab"]
    bus.until(servers)
    before = bus.socket.stat()
    os.utime(bus.socket, (0, 0))
    deadline = time.monotonic() + LIMIT
    while True:
        with contextlib.suppress(FileNotFoundError):
            if bus.socket.stat().st_mtime > 0:
                break
        assert time.monotonic() < deadline, before
        time.sleep(0.005)
    bus.until(servers)
    end(*servers)


def mute_host(bus):
    """A host that takes connections and never answers slows down nobody."""
    bus.directory.mkdir(parents=True, mode=0o700)
    with (open(bus.socket.with_suffix(".lock"), "w") as lock,
          contextlib.closing(socket.socket(socket.AF_UNIX)) as listener):
        fcntl.flock(lock, fcntl.LOCK_EX)
        listener.bind(str(bus.socket))
        listener.listen()
        servers = [bus.start(name) for name in "ab"]
        for server in servers:
            server.listening()
            assert server.post("answer").startswith("200 ")
            server.wait("event=peers_silent")
    bus.until(servers)
    end(*servers)


def no_directory(bus):
    """Without the directory a server says so once and runs."""
    Path(bus.root, "gufo").write_text("")
    server = bus.start("a")
    server.listening()
    assert server.post("answer").startswith("200 ")
    server.wait("event=peers_unavailable")
    end(server)
    assert sum("peer" in line for line in server.lines) == 1, server.lines


def run(program, scenario):
    # A socket name has at most 107 bytes, which a build directory may exceed.
    with tempfile.TemporaryDirectory(prefix="gufo-", dir="/tmp") as root:
        begin = time.monotonic()
        scenario(Bus(program, root))
        print(f"{scenario.__name__}: {time.monotonic() - begin:.1f} s", flush=True)


def main():
    scenarios = (three, killed_host, stopped_host, stopped_member, loading,
                 too_large, cgroup_limit, loads_on_demand, at_once,
                 replaced_socket, mute_host, no_directory)
    try:
        with ThreadPoolExecutor(4) as pool:
            for result in [pool.submit(run, sys.argv[1], scenario)
                           for scenario in scenarios]:
                result.result()
    finally:
        for process in Server.running:
            if process.poll() is None:
                process.kill()


if __name__ == "__main__":
    main()
