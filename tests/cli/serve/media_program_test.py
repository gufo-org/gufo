#!/usr/bin/env python3
"""`gufo serve audio-generation|frame-postprocess|object-generation` as
processes, with the models of media_models.cpp and programs that stand in for
FFmpeg: answers, jobs, logs, files and exit codes as recorded.

    media_program_test.py <gufo_services_program> [--record]
"""

import base64
import contextlib
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import re
import struct
import sys
import tempfile
import time
import zlib

import services_program_test as services

GOLDEN = Path(__file__).with_name("media_program.golden")
COMMANDS = {"audio": "audio-generation", "frames": "frame-postprocess",
            "object": "object-generation"}
# Stands in for ffprobe and ffmpeg: a video is text that says what happens.
FFMPEG = r'''#!%s
import os, pathlib, sys, time
def hang():
    print("began ffmpeg", os.getpid(), file=sys.stderr, flush=True)
    time.sleep(60)
arguments = sys.argv[1:]
paths = [arguments[i + 1] for i, a in enumerate(arguments) if a == "-i"]
source = pathlib.Path(paths[0] if paths else arguments[-1])
text = source.read_bytes()
upload = source.with_name("input-video")
if "probe" in pathlib.Path(sys.argv[0]).name:
    if b"broken" in text:
        sys.exit("moov atom not found")
    if b"probe" in text:
        hang()
    width, height = ((3842, 2160) if b"huge" in text else
                     (3840, 2160) if b"big" in text else (4, 2))
    print('{"streams":[{"codec_type":"video","width":%%d,"height":%%d,'
          '"avg_frame_rate":"2/1"}]}' %% (width, height))
    sys.exit()
if b"slow" in text:
    pathlib.Path(arguments[-1]).write_bytes(b"part")
    hang()
if b"long" in text:
    pathlib.Path(arguments[-1]).write_bytes(bytes(3601 * 32))
elif b"big" in text:
    # 259 frames, without their 8 GiB.
    with open(arguments[-1], "wb") as raw:
        raw.truncate(259 * 3840 * 2160 * 4)
elif arguments[-1].endswith(".rgba"):
    pathlib.Path(arguments[-1]).write_bytes(
        b"".join(bytes([10 * n]) * 32 for n in (1, 2, 3)))
else:
    if upload.exists() and b"late" in upload.read_bytes():
        hang()
    pathlib.Path(arguments[-1]).write_bytes(
        b"an MP4 of %%d bytes" %% len(text))
'''


def picture():
    def chunk(kind, data):
        return (struct.pack(">I", len(data)) + kind + data +
                struct.pack(">I", zlib.crc32(kind + data)))
    data = (b"\x89PNG\r\n\x1a\n" +
            chunk(b"IHDR", struct.pack(">IIBBBBB", 2, 1, 8, 2, 0, 0, 0)) +
            chunk(b"IDAT", zlib.compress(b"\0" + bytes([9, 8, 7] * 2))) +
            chunk(b"IEND", b""))
    return "data:image/png;base64," + base64.b64encode(data).decode()


def video(text="a clip"):
    return "data:video/mp4;base64," + base64.b64encode(text.encode()).decode()


# Every route that makes a job, with its server and the least it needs.
ROUTES = {
    "music": ("audio", "/v1/audio/music", {"prompt": "a tune", "seed": 7, "duration": 1}),
    "sound effects": ("audio", "/v1/audio/sound-effects",
                      {"prompt": "rain", "video": video()}),
    "video upscale": ("frames", "/v1/videos/upscale",
                      {"video": video(), "scale": 2}),
    "interpolate": ("frames", "/v1/videos/interpolate",
                    {"video": video(), "multiplier": 2}),
    "object": ("object", "/v1/3d/generations", {"prompt": "a cup"}),
}
IMAGE = "/v1/images/upscale"


class Server(services.Server):
    def __init__(self, program, kind, directory, root, *options, **more):
        self.root = Path(directory, root)
        super().__init__(program, COMMANDS[kind], directory, "--root",
                         str(self.root), *options, **more)

    def make(self, path, fields, wait=False, do=None, **more):
        """Asks for a job, whose model does `do`; `wait` holds the reply until
        the job ended."""
        if do is not None:
            more["gufo"] = {"do": do}
        answer = self.ask("POST", path, json.dumps({**fields, **more}),
                          {"Content-Type": "application/json",
                           **({"Prefer": "wait"} if wait else {})},
                          ("Location", "Content-Type"))
        if wait and "Location=" in answer:
            self.finished(answer.split()[1].rsplit("/", 1)[1])
        return answer

    def finished(self, job):
        """Waits for the line that ends a job, for a reply can overtake it."""
        self.wait(f"job={job} event=finished")

    def polled(self, method, path, status):
        return super().polled(method, path, status) or (
            method == "GET" and re.search(r"/[a-z]+_[0-9a-f]{24}(/\w+)?$", path))

    def job(self, path, fields, **more):
        """The ID of a new job."""
        answer = self.make(path, fields, **more)
        assert answer.startswith("202"), answer
        return json.loads(answer[answer.index("{"):])["id"]

    def ended(self, path, job):
        """The status of a job once it ended; its answers are not shown, for
        their number depends on the clock."""
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline:
            answer = self.ask("GET", f"{path}/{job}")
            if not re.search(r'"status":"(queued|in_progress)"', answer):
                self.finished(job)
                return answer
            time.sleep(0.02)
        raise AssertionError("the job did not end")

    def files(self):
        """What the directory of each job holds; their IDs are random."""
        return "; ".join(sorted(
            " ".join((job.name.split("_")[0], *sorted(
                path.name for path in job.iterdir())))
            for job in self.root.iterdir() if job.name != ".lock")) or "nothing"


def masked(text, directory):
    # The programs lie beside it.
    text = services.masked(text, directory).replace(
        os.path.dirname(directory), "<base>")
    for old, new in ((r"\b([a-z]+[-_])[0-9a-f]{24}\b", r"\1<job>"),
                     (r'"(\w+_at)":\d+', r'"\1":N'),
                     (r"[^\n]*began ffmpeg \d+\n", "")):
        text = re.sub(old, new, text)
    return re.sub(r"[^\n -~]", lambda byte: f"\\x{ord(byte[0]):02x}", text)


def lifecycle(program, name, directory):
    kind, path, fields = ROUTES[name]
    server = Server(program, kind, directory, f"root {name}")
    server.listening()
    out = [f"GET {url}: {server.ask('GET', url)}\n"
           for url in ("/health", "/ready", "/v1/models", path)]
    for task in ("answer", "silent", "fail", "throw", "refuse"):
        out.append(f"{task}: {server.make(path, fields, True, do=task)}\n")
    out.append(f"unknown field: {server.make(path, fields, nothing=1)}\n")
    out.append(f"not JSON: {server.ask('POST', path, '{')}\n")
    first = server.job(path, fields)
    job = server.ended(path, first)
    out.append(f"job: {job}\n")
    times = json.loads(job[job.index("{"):])
    out.append(f"kept: {times['expires_at'] - times['completed_at']} s\n")
    for part in ("content", "score", "nothing"):
        got = server.ask("GET", f"{path}/{first}/{part}", None, (),
                         ("Content-Type",))
        out.append(f"{part}: {got}\n")
    out.append(f"files: {server.files()}\n")
    for call in ("GET", "DELETE", "DELETE", "GET"):
        out.append(f"{call}: {server.ask(call, f'{path}/{first}')}\n")
    failed = server.job(path, fields, do="fail")
    out.append(f"failed job: {server.ended(path, failed)}\n")
    out.append(f"its content: "
               f"{server.ask('GET', f'{path}/{failed}/content')}\n")
    server.end()
    out.append(f"files after the end: {server.files()}\n")
    out.append(quiet(server))
    return "".join(out)


def quiet(server):
    """The exit status and the log without requests, whose number depends on
    the clock."""
    lines = [line for line in server.lines if "[http]" not in line]
    return f"exit={server.process.returncode}\n" + "".join(
        "  | " + line for line in lines)


def queue(program, name, directory):
    kind, path, fields = ROUTES[name]
    server = Server(program, kind, directory, f"root {name}")
    server.listening()
    running = server.job(path, fields, do="wait")
    server.wait("began wait")
    waiting = [server.job(path, fields) for _ in range(4)]
    out = [f"running: {server.ask('GET', f'{path}/{running}')}\n",
           f"queued: {server.ask('GET', f'{path}/{waiting[0]}')}\n",
           f"its content: "
           f"{server.ask('GET', f'{path}/{waiting[0]}/content')}\n",
           f"full: {server.make(path, fields)}\n",
           f"health: {server.ask('GET', '/health')}\n",
           f"drop one: {server.ask('DELETE', f'{path}/{waiting.pop(1)}')}\n",
           f"stop the first: {server.ask('DELETE', f'{path}/{running}')}\n"]
    out += [f"then: {server.ended(path, job)}\n" for job in waiting]
    out.append(f"files: {server.files()}\n")
    server.end()
    return "".join(out) + quiet(server)


def stop_while_running(program, name, task, directory):
    """The server stops with a job at work and one that waits, and another
    takes the root over."""
    kind, path, fields = ROUTES[name]
    server = Server(program, kind, directory, f"root {name}")
    server.listening()
    server.job(path, fields, do=task)
    server.wait("began")
    server.job(path, fields)
    server.end()
    out = f"files: {server.files()}\n" + quiet(server)
    (server.root / "music_left").mkdir()
    server = Server(program, kind, directory, f"root {name}")
    server.listening()
    out += f"files of the next: {server.files()}\n"
    return out + server.end().split("\n", 1)[0] + "\n"


def device_lost(program, name, directory):
    kind, path, fields = ROUTES[name]
    server = Server(program, kind, directory, f"root {name}")
    server.listening()
    with contextlib.suppress(OSError):
        server.make(path, fields, do="lose")
    status = server.process.wait(30)
    server.reader.join()
    server.process.stdout.close()
    # The job ends while the process already does: in no fixed order, and the
    # line that says so may be lost.
    return f"exit={status}\n" + "".join(sorted(
        "  | " + line.split(" ", 2)[-1] for line in server.lines
        if "[http]" not in line and "event=finished" not in line))


def videos(program, name, directory):
    """What FFmpeg does to a job."""
    kind, path, fields = ROUTES[name]
    server = Server(program, kind, directory, f"root {name}")
    server.listening()
    out = [f"broken: "
           f"{server.make(path, {**fields, 'video': video('broken')}, True)}\n"]
    # The limits of a server's videos; the size for sound is scaled down.
    for text in ("long",) if kind == "audio" else ("long", "big", "huge"):
        answer = server.make(path, {**fields, "video": video(text)}, True)
        out.append(f"{text}: {answer}\n")
    slow = server.job(path, {**fields, "video": video("slow")})
    server.wait("began ffmpeg")
    out.append(f"slow: {server.ask('DELETE', f'{path}/{slow}')}\n")
    # Sound with a video becomes a video; the others are one.
    more = {"response_format": "mp4"} if kind == "audio" else {}
    server.finished(slow)
    first = server.job(path, fields, **more)
    out.append(f"a video: {server.ended(path, first)}\n")
    again = {key: value for key, value in fields.items() if key != "video"}
    answer = server.make(path, again, True, video_id=first)
    out.append(f"of a job: {answer}\n")
    out.append(f"of no job: {server.make(path, again, video_id='nothing')}\n")
    out.append(f"without one: {server.make(path, again)}\n")
    server.job(path, {**fields, "video": video("slow")})
    server.changed.acquire()
    server.changed.wait_for(lambda: sum(
        "began ffmpeg" in line for line in server.lines) == 2, 30)
    server.changed.release()
    server.end()
    out.append(f"files: {server.files()}\n")
    return "".join(out) + quiet(server)


def program_of(server, count=1):
    """The process of the FFmpeg that hangs, the `count`th of the server."""
    def found():
        return re.findall(r"began ffmpeg (\d+)\n", "".join(server.lines))
    with server.changed:
        assert server.changed.wait_for(lambda: len(found()) >= count, 30)
    return found()[count - 1]


def gone(process):
    """Whether a process ends soon, and is not left for its parent to reap."""
    deadline = time.monotonic() + 5
    while os.path.exists(f"/proc/{process}"):
        if time.monotonic() > deadline:
            os.kill(int(process), 9)
            return "still there"
        time.sleep(0.01)
    return "gone"


def ffmpeg_ends(program, name, directory):
    """A job ends, and its server, while a program reads the video (probe),
    decodes it (slow) or encodes the result (late)."""
    kind, path, fields = ROUTES[name]
    more = {"response_format": "mp4"} if kind == "audio" else {}
    out = ""
    for step in ("probe", "slow", "late"):
        request = {**fields, **more, "video": video(step)}
        server = Server(program, kind, directory, f"root {name}")
        server.listening()
        job = server.job(path, request)
        process = program_of(server)
        out += f"{step}: {server.ask('DELETE', f'{path}/{job}')}\n"
        server.finished(job)
        out += f"its program: {gone(process)}, files: {server.files()}\n"
        server.job(path, request)
        process = program_of(server, 2)
        waiting = [server.job(path, fields) for _ in range(4)]
        out += f"full: {server.make(path, fields)}\n"
        server.ask("DELETE", f"{path}/{waiting[0]}")
        out += f"one less: {server.make(path, fields)[:3]}\n"
        server.end()
        out += f"its program: {gone(process)}, files: {server.files()}\n"
        out += quiet(server)
    return out


def lost_beside_ffmpeg(program, directory):
    """An image loses the device while FFmpeg works for a job."""
    _, path, fields = ROUTES["video upscale"]
    server = Server(program, "frames", directory, "root lost")
    server.listening()
    server.job(path, {**fields, "video": video("slow")})
    process = program_of(server)
    server.job(path, fields)
    with contextlib.suppress(OSError):
        server.make(IMAGE, {"image": picture(), "scale": 2}, do="lose")
    status = server.process.wait(30)
    out = f"exit={status}\nits program: {gone(process)}\n"
    server.reader.join()
    server.process.stdout.close()
    return out


def image(program, directory):
    fields = {"image": picture(), "scale": 2}
    server = Server(program, "frames", directory, "root image")
    server.listening()
    out = [f"{task}: {server.make(IMAGE, fields, do=task)}\n"
           for task in ("answer", "silent", "fail", "throw", "refuse")]
    out.append(f"scale: {server.make(IMAGE, fields, scale=3)}\n")
    out.append(f"bad image: {server.make(IMAGE, fields, image=video())}\n")
    _, path, clip = ROUTES["video upscale"]
    # An image waits for the job that has the model.
    job = server.job(path, clip, do="wait")
    server.wait("began wait")
    with ThreadPoolExecutor(1) as pool:
        answer = pool.submit(server.make, IMAGE, fields)
        time.sleep(0.1)
        out.append(f"waits: {not answer.done()}\n")
        server.ask("DELETE", f"{path}/{job}")
        out.append(f"then: {answer.result()}\n")
    # Its client leaves while the model works. The job's worker and the
    # requests log their ends after the answers, so await those lines first.
    server.wait(f"job={job} event=finished")
    server.settled()
    server.lines.clear()
    data = json.dumps({**fields, "gufo": {"do": "wait"}}).encode()
    client = services.socket.create_connection(("127.0.0.1", server.port), 30)
    client.sendall(f"POST {IMAGE} HTTP/1.1\r\nHost: x\r\nContent-Type: "
                   f"application/json\r\nContent-Length: {len(data)}\r\n\r\n".encode() + data)
    server.wait("began wait")
    client.close()
    server.wait("cancelled wait")
    server.wait("event=completed")
    out.append(f"after: {server.make(IMAGE, fields)}\n")
    return "".join(out) + server.end()


def loads(program, kind, directory):
    """Launches that end without a server."""
    serve = ("serve", COMMANDS[kind])
    root = ("--root", f"{directory}/root {kind}")
    model = (*serve, *root, "--model")
    lines = [(*serve, *root), (*model, f"{directory}/refused"),
             (*model, f"{directory}/broken"),
             (*model, f"{directory}/incomplete"),
             (*model, f"{directory}/unknown"),
             (*model, f"{directory}/model", "--ttl", "0"),
             (*model, f"{directory}/model", "--ttl", "31536001"),
             (*model, f"{directory}/model", "--host", "bad"),
             (*model, f"{directory}/refused", "--fake-size", "3"),
             (*model, f"{directory}/refused", "--fake-size", "x")]
    # The system words why it cannot make the root.
    return "".join(services.command(program, directory, *line)
                   for line in lines) + services.command(
        program, directory, *serve, "--model", f"{directory}/model", "--root",
        f"{directory}/a file", posix=True)


def starts(program, kind, directory):
    """Launches that end with a server."""
    out = ""
    for name, *options in (
            ("model",), ("unnamed",),
            ("unnamed", "--served-model-name", "first",
             "--served-model-name", "second"),
            ("model", "--served-model-name", services.LONG[0],
             "--fake-size", "3", "--ttl", "5")):
        server = Server(program, kind, directory, f"root {kind}", *options,
                        model=name)
        models = server.first(lambda: server.ask("GET", "/v1/models"))
        out += f"{' '.join((name, *options))}: {models}\n"
        if name == "model" and not options:
            other = services.command(
                program, directory, "serve", COMMANDS[kind], "--root",
                f"{directory}/root {kind}", "--model", f"{directory}/model")
            out += "a second server: " + re.sub(r"process \d+", "process N",
                                                other)
        out += server.end()
    return out


def scenarios(program):
    for kind in COMMANDS:
        yield f"{kind} loads", loads, (program, kind)
    if not services.POSIX:
        # The programs that stand in for FFmpeg are scripts, and no signal
        # asks a server to stop there.
        return
    for name in ROUTES:
        yield f"{name} lifecycle", lifecycle, (program, name)
        yield f"{name} queue", queue, (program, name)
        for task in ("wait", "hold"):
            yield (f"{name} stop during '{task}'", stop_while_running,
                   (program, name, task))
        yield f"{name} device lost", device_lost, (program, name)
        if "video" in ROUTES[name][2]:
            yield f"{name} videos", videos, (program, name)
            yield f"{name} ffmpeg ends", ffmpeg_ends, (program, name)
    yield "image upscale", image, (program,)
    yield "device lost beside ffmpeg", lost_beside_ffmpeg, (program,)
    for kind in COMMANDS:
        yield f"{kind} starts", starts, (program, kind)


def run(work, args, base, number):
    """Runs a scenario in a directory of its own."""
    directory = os.path.join(base, str(number))
    for name in ("model", "unnamed", "refused", "unknown", "incomplete",
                 "broken"):
        Path(directory, name).mkdir(parents=True)
    Path(directory, "a file").touch()
    return masked(work(*args, directory), directory)


def main():
    program = os.path.abspath(sys.argv[1])
    with tempfile.TemporaryDirectory() as directory:
        for name in ("FFMPEG", "FFPROBE"):
            script = Path(directory, name.lower())
            script.write_text(FFMPEG % sys.executable, encoding="utf-8")
            script.chmod(0o755)
            services.ENV[f"GUFO_{name}"] = str(script)
        with ThreadPoolExecutor(6) as pool:
            results = [(name, pool.submit(run, work, args, directory, number))
                       for number, (name, work, args) in enumerate(
                           scenarios(program))]
            try:
                actual = {name: result.result() for name, result in results}
            finally:
                pool.shutdown(wait=False, cancel_futures=True)
                for process in services.Server.running:
                    process.kill()
    return services.compare(actual, GOLDEN)


if __name__ == "__main__":
    sys.exit(main())
