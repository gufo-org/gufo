#!/usr/bin/env python3
"""Runs `gufo serve image|video` as the processes a user has: launch, LoRA
adapters, replies, cancellation, a lost device and shutdown, and for videos the
queue, the job files and what the next server makes of them.

`vision_program.golden` holds what processes with models that need no weights
sent, logged and exited with while the services were still C++ (vision_models.cpp
has the models: the first word of a prompt says what they do). A video server
starts only in a build with HIP; without it, its launches that fail are
compared. `--record` prints the results of all sections instead.
"""

import base64
import contextlib
import hashlib
import json
import os
from pathlib import Path
import re
import struct
import sys
import tempfile
import time
import zlib
from concurrent.futures import ThreadPoolExecutor

import media_program_test as media
import services_program_test as services

GOLDEN = Path(__file__).with_name("vision_program.golden")
GENERATE = "/v1/images/generations"
EDIT = "/v1/images/edits"
SDAPI = "/sdapi/v1/"
VIDEOS = "/v1/videos"
SMALL = {"size": "256x256", "seed": 7}
ADAPTERS = ("style", "detail", "refused", "broken")


def form(fields):
    """A multipart body; a pair holds the name and the bytes of a file."""
    parts = []
    for name, value in fields:
        extra = ""
        if isinstance(value, tuple):
            extra, value = f'; filename="{value[0]}"', value[1]
        else:
            value = str(value).encode()
        parts.append(f'--B\r\nContent-Disposition: form-data; name="{name}"'
                     f"{extra}\r\n\r\n".encode() + value + b"\r\n")
    return b"".join(parts) + b"--B--\r\n"


def png():
    return base64.b64decode(media.picture().split(",")[1])


def mask():
    """Two pixels, the first transparent and the second white."""
    def chunk(kind, data):
        return (struct.pack(">I", len(data)) + kind + data +
                struct.pack(">I", zlib.crc32(kind + data)))
    return (b"\x89PNG\r\n\x1a\n" +
            chunk(b"IHDR", struct.pack(">IIBBBBB", 2, 1, 8, 6, 0, 0, 0)) +
            chunk(b"IDAT", zlib.compress(bytes([0, 0, 0, 0, 0] + [255] * 4))) +
            chunk(b"IEND", b""))


def short(text):
    """Images in base64 as their length and digest."""
    return re.sub(r"[A-Za-z0-9+/]{200,}={0,2}", lambda found: (
        f"<{len(found[0])} characters, "
        f"{hashlib.sha256(found[0].encode()).hexdigest()[:12]}>"), text)


def masked(text, directory):
    text = media.masked(text, directory)
    for old, new in ((r'"created":\d+', '"created":N'),
                     (r'"job_timestamp":"\d+"', '"job_timestamp":"N"'),
                     (r'"eta_relative":[\d.]+', '"eta_relative":N')):
        text = re.sub(old, new, text)
    return text


class Server(services.Server):
    def polled(self, method, path, status):
        return super().polled(method, path, status) or (
            method == "GET" and path.startswith(SDAPI))

    def send_json(self, path, fields):
        return short(self.ask("POST", path, json.dumps(fields),
                              {"Content-Type": "application/json"}))

    def send_form(self, path, fields):
        return short(self.ask("POST", path, form(fields), {
            "Content-Type": "multipart/form-data; boundary=B"}))

    def make(self, prompt, **more):
        return self.send_json(GENERATE, {"prompt": prompt, **SMALL, **more})

    def leave_open(self, path, fields):
        """Sends a request whose answer nobody has read yet."""
        data = json.dumps(fields).encode()
        client = services.socket.create_connection(("127.0.0.1", self.port), 30)
        client.sendall(f"POST {path} HTTP/1.1\r\nHost: x\r\nContent-Type: "
                       f"application/json\r\nContent-Length: {len(data)}\r\n"
                       "\r\n".encode() + data)
        return client


def adapters(directory, *names):
    return [item for name in names
            for item in ("--lora", f"{name}={directory}/{name}.safetensors")]


def image_loads(program, directory):
    serve = ("serve", "image")
    model = (*serve, "--model")
    fine = f"{directory}/model"
    lines = [
        serve, (*model, f"{directory}/refused"), (*model, f"{directory}/broken"),
        (*model, f"{directory}/odd"), (*model, f"{directory}/unknown"),
        (*model, fine, "--host", "bad"), (*model, fine, "--host", "192.0.2.1"),
        (*model, f"{directory}/refused", "--fake-size", "3"),
        (*model, fine, "--steps-default", "1"),
        (*model, fine, "--lora", "style"),
        (*model, fine, "--lora", f"style={directory}/none.safetensors"),
        (*model, fine, *adapters(directory, "style", "style")),
        (*model, fine, *adapters(directory, "style", "refused")),
        (*model, fine, *adapters(directory, "broken")),
        (*model, fine, "--lora-default", "style:1"),
        (*model, fine, *adapters(directory, "style"), "--lora-default",
         "style:nan"),
        (*model, fine, *adapters(directory, "style"), "--lora-default",
         "style:11"),
        (*model, fine, "--lora-sigmas", "style:1,0.5"),
        (*model, fine, *adapters(directory, "style"), "--lora-sigmas",
         "style:0.5,1")]
    return "".join(services.command(program, directory, *line)
                   for line in lines)


def video_loads(program, hip, directory):
    serve = ("serve", "video", "--root", f"{directory}/root")
    model = (*serve, "--model")
    fine = f"{directory}/model"
    lines = [serve, (*model, fine, "--ttl", "0"),
             (*model, fine, "--ttl", "9223372036854775808"),
             (*model, fine, "--host", "bad")]
    if hip:
        lines += [(*model, f"{directory}/{name}")
                  for name in ("incomplete", "silent", "odd")]
        lines += [(*model, fine, "--host", "192.0.2.1"),
                  ("serve", "video", "--model", fine, "--root",
                   f"{directory}/a file")]
    else:
        lines += [(*model, fine), (*model, f"{directory}/broken")]
    return "".join(services.command(program, directory, *line)
                   for line in lines)


def image_starts(program, directory):
    out = []
    for name, *options in (
            ("model",), ("undeclared",), ("no edits",),
            ("model", "--served-model-name", services.LONG[0],
             "--served-model-name", "second", "--fake-size", "3"),
            ("model", *adapters(directory, "style", "detail"),
             "--lora-default", "detail:0.5", "--steps-default", "6",
             "--lora-sigmas", "style:shift:1,0.75,0.5,0.25")):
        server = Server(program, "image", directory, *options, model=name)
        out.append(f"--- {name} {len(options)} options\n")
        server.listening()
        for path in ("/v1/models", "/health", SDAPI + "loras",
                     SDAPI + "options", SDAPI + "sd-models"):
            out.append(f"{path}: {short(server.ask('GET', path))}\n")
        out.append(f"answer: {server.make('answer')}\n")
        out.append(f"by its alias: {server.make('answer', model='second')}\n")
        out.append(f"edit: " + server.send_form(EDIT, [
            ("prompt", "answer"), ("size", "256x256"), ("seed", 1),
            ("image", ("a.png", png()))]) + "\n")
        out.append(server.end())
    return "".join(out)


def image_requests(program, directory):
    server = Server(program, "image", directory,
                    *adapters(directory, "style", "detail"),
                    "--lora-default", "detail:0.5")
    server.listening()
    url = media.picture()
    out = []
    for name, more in (
            ("two", {"n": 2}), ("steps", {"steps": 9}),
            ("wrong size", {"size": "1x1"}), ("wrong steps", {"steps": 1}),
            ("guided", {"guidance_scale": 3, "negative_prompt": "blur"}),
            ("transparent", {"background": "transparent"}),
            ("one adapter", {"loras": [{"name": "style", "scale": 0.25}]}),
            ("no adapter", {"loras": []}),
            ("no such adapter", {"loras": [{"name": "none"}]}),
            ("adapter twice", {"loras": [{"name": "style"},
                                         {"name": "style"}]}),
            ("wrong scale", {"loras": [{"name": "style", "scale": 1e9}]}),
            ("no such model", {"model": "other"})):
        out.append(f"{name}: {server.make('answer', **more)}\n")
    for task in ("invalid", "throw", "memory", "answer", ""):
        out.append(f"'{task}': {server.make(task)}\n")
    for name, fields in (
            ("mask", [("image", ("a.png", png())), ("mask", ("m.png", mask()))]),
            ("mask of nothing", [("image", ("a.png", png())),
                                 ("mask", ("m.png", png()))]),
            ("two images", [("image[]", ("a.png", png())),
                            ("image[]", ("b.png", png()))]),
            ("strength", [("image", ("a.png", png())), ("strength", 0.5)]),
            ("no picture", [("image", ("a.png", b"text"))]),
            ("no image", [])):
        out.append(f"edit with {name}: " + server.send_form(EDIT, [
            ("prompt", "answer"), ("size", "256x256"), ("seed", 1),
            *fields]) + "\n")
    loras = json.loads(server.ask("GET", SDAPI + "loras").split(" ", 1)[1])
    sized = {"prompt": "answer", "width": 256, "height": 256, "seed": 7}
    for name, fields in (
            ("plain", {}), ("two", {"batch_size": 2}),
            ("adapter", {"lora": [{"path": loras[0].get("path"),
                                   "multiplier": 0.5}]}),
            ("no such adapter", {"lora": [{"path": "none"}]}),
            ("invalid", {"prompt": "invalid"}), ("throw", {"prompt": "throw"}),
            ("memory", {"prompt": "memory"})):
        out.append(f"txt2img {name}: "
                   f"{server.send_json(SDAPI + 'txt2img', sized | fields)}\n")
    for name, fields in (
            ("plain", {"init_images": [url]}), ("without an image", {}),
            ("mask", {"init_images": [url], "mask": url,
                      "inpainting_mask_invert": 1}),
            ("wrong base64", {"init_images": ["%"]})):
        out.append(f"img2img {name}: "
                   f"{server.send_json(SDAPI + 'img2img', sized | fields)}\n")
    out.append(f"progress: {server.ask('GET', SDAPI + 'progress')}\n")
    return "".join(out) + server.end()


def image_cancel(program, path, directory):
    """A client leaves while its image is made, and one while it waits."""
    server = Server(program, "image", directory)
    server.listening()
    fields = {"prompt": "wait", "width": 256, "height": 256, "seed": 7}
    if path == GENERATE:
        fields = {"prompt": "wait", **SMALL}
    first = server.leave_open(path, fields)
    server.wait("began wait")
    second = server.leave_open(path, fields | {"prompt": "never"})
    server.wait("r2 event=received")
    second.close()
    server.wait("request=r2 event=completed")
    first.close()
    server.wait("cancelled wait")
    server.wait("request=r1 event=completed")
    out = f"after: {server.make('answer')}\n"
    # Both ended by themselves: the lines of each in order.
    return out + server.end()


def image_full(program, directory):
    """More requests than a server takes while one is at work."""
    server = Server(program, "image", directory)
    server.listening()
    first = server.leave_open(GENERATE, {"prompt": "wait", **SMALL})
    server.wait("began wait")
    waiting = []
    for number in range(2, 18):
        waiting.append(server.leave_open(GENERATE, {"prompt": "answer", **SMALL}))
        time.sleep(0.02)
    time.sleep(0.3)
    answers = []
    for client in waiting:
        client.settimeout(0.05)
        try:
            answers.append(client.recv(1 << 16).split(b"\r\n", 1)[0].decode()
                           or "closed")
        except TimeoutError:
            answers.append("waits")
        except OSError as error:
            answers.append(type(error).__name__)
    first.close()
    ended = []
    for client, answer in zip(waiting, answers):
        if answer == "waits":
            client.settimeout(30)
            ended.append(client.recv(1 << 16).split(b"\r\n", 1)[0].decode())
        client.close()
    out = f"while one works: {answers}\nthen: {ended}\n"
    return out + server.end().split("\n", 1)[0] + "\n"


def image_stop(program, task, directory):
    server = Server(program, "image", directory)
    server.listening()
    out = ""
    with contextlib.closing(server.leave_open(
            GENERATE, {"prompt": task, **SMALL})) as client:
        server.wait(f"began {task}")
        server.stop()
        with contextlib.suppress(OSError):
            answer = client.recv(1 << 16).split(b"\r\n", 1)[0].decode()
            out = f"the client reads: {answer!r}\n"
    return out + server.end(stop=False)


def image_lost(program, path, directory):
    server = Server(program, "image", directory)
    server.listening()
    fields = {"prompt": "lose", "width": 256, "height": 256, "seed": 7}
    if path == GENERATE:
        fields = {"prompt": "lose", **SMALL}
    return (f"lose: {server.send_json(path, fields)}\n" +
            server.end(stop=False))


class Videos(media.Server):
    """A video server; its jobs do what the first word of the prompt says."""

    def __init__(self, program, directory, *options):
        self.root = Path(directory, "root")
        services.Server.__init__(self, program, "video", directory, "--root",
                                 str(self.root), *options)
        self.listening()

    def order(self, prompt="answer", **more):
        gufo = {"seed": 7, **more.pop("gufo", {})}
        return self.ask("POST", VIDEOS, json.dumps({
            "model": "minimax-h3", "prompt": prompt, "size": "512x512",
            "seconds": 5, "gufo": gufo, **more}), {"Content-Type": "application/json"}, ("Location",))

    def job(self, *args, **more):
        answer = self.order(*args, **more)
        assert '"id":"video_' in answer, answer
        return re.search(r'"id":"(video_[0-9a-f]{24})"', answer)[1]

    def finished(self, job):
        with self.changed:
            assert self.changed.wait_for(lambda: any(
                re.search(rf"job={job} event=(completed|failed|cancelled|"
                          r"finished|deleted)", line)
                for line in self.lines), 30), "".join(self.lines)

    def state(self, job):
        return self.ask("GET", f"{VIDEOS}/{job}")

    def files(self):
        return "; ".join(sorted(
            " ".join((job.name.split("_")[0], *sorted(
                str(path.relative_to(job)) for path in job.rglob("*"))))
            for job in self.root.iterdir()
            if not job.name.startswith("."))) or "nothing"

    def reports(self, job):
        """The files of a job a user may read, as they are."""
        return "".join(
            f"{path.name}: {path.read_text(errors='backslashreplace')}\n"
            for path in sorted(Path(self.root, job).glob("*.json")))


def video_jobs(program, directory):
    """Each way a job can end, its replies and its files."""
    server = Videos(program, directory)
    out = [f"health: {server.ask('GET', '/health')}\n",
           f"models: {server.ask('GET', '/v1/models')}\n"]
    kept = {}
    for name, prompt, more in (
            ("answer", "answer", {}), ("fail", "fail", {}),
            ("silent", "silent", {}), ("throw", "throw", {}),
            ("lose", "lose", {}), ("empty", "empty", {}),
            ("frames", "answer", {"size": "256x256", "gufo": {
                "preset": "dev", "output_format": "ppm"}}),
            ("keyframes", "answer", {"first_frame": media.picture(),
                                     "last_frame": media.picture()})):
        order = server.order(prompt, **more)
        out.append(f"{name}: {order}\n")
        found = re.search(r'"id":"(video_[0-9a-f]{24})"', order)
        if not found:
            continue
        job = kept[name] = found[1]
        out.append(f"  ended: {server.ended(VIDEOS, job)}\n"
                   f"  content: {server.ask('GET', f'{VIDEOS}/{job}/content')}\n"
                   f"{server.reports(job)}")
    job = kept["answer"]
    content = f"{VIDEOS}/{job}/content"
    for value in ("bytes=2-4", "bytes=-3", "bytes=20-"):
        out.append(f"{value}: " + server.ask(
            "GET", content, headers={"Range": value},
            shown=("Content-Range", "Content-Type")) + "\n")
    out.append(f"refused: {server.order(gufo={'preset': 'none'})}\n"
               f"too long: {server.order(seconds=7)}\n"
               f"no video: {server.state('video_' + 24 * '0')}\n"
               f"files: {server.files()}\n"
               f"delete: {server.ask('DELETE', f'{VIDEOS}/{job}')}\n"
               f"again: {server.ask('DELETE', f'{VIDEOS}/{job}')}\n"
               f"files: {server.files()}\n")
    server.end()
    out.append("--- the next server\n")
    out.append(media.quiet(server))
    server = Videos(program, directory)
    out += [f"{name}: {server.state(job)}\n" for name, job in kept.items()]
    out.append(f"files: {server.files()}\n")
    server.end()
    return "".join(out) + media.quiet(server)


def video_lost(program, directory):
    """No request needs to come after the job for the server to end."""
    server = Videos(program, directory)
    server.job("lose for good")
    status = server.process.wait(30)
    server.reader.join()
    server.process.stdout.close()
    lost = sorted("  | " + line.split(" ", 2)[-1] for line in server.lines
                  if "event=device_lost" in line)
    return f"exit={status}\n{''.join(lost)}"


def video_queue(program, directory):
    server = Videos(program, directory)
    running = server.job("wait")
    server.wait("began wait")
    waiting = server.job()
    out = [f"running: {server.state(running)}\n",
           f"queued: {server.state(waiting)}\n",
           f"its content: {server.ask('GET', f'{VIDEOS}/{waiting}/content')}\n",
           f"full: {server.order()}\n",
           f"health: {server.ask('GET', '/health')}\n",
           f"files: {server.files()}\n",
           f"drop it: {server.ask('DELETE', f'{VIDEOS}/{waiting}')}\n"]
    waiting = server.job()
    out += [f"stop the first: {server.ask('DELETE', f'{VIDEOS}/{running}')}\n",
            f"then: {server.ended(VIDEOS, waiting)}\n",
            f"the first: {server.state(running)}\n",
            f"files: {server.files()}\n"]
    server.end()
    return "".join(out) + media.quiet(server)


def video_stop(program, task, directory):
    """The server stops with a job at work and one that waits, and the next
    finds both."""
    server = Videos(program, directory)
    done = server.job()
    server.ended(VIDEOS, done)
    first = server.job(task)
    server.wait(f"began {task}")
    second = server.job()
    server.end()
    out = f"files: {server.files()}\n" + media.quiet(server)
    server = Videos(program, directory)
    out += "".join(f"{name}: {server.state(job)}\n" for name, job in (
        ("done", done), ("at work", first), ("waiting", second)))
    out += f"files: {server.files()}\n"
    server.end()
    return out + media.quiet(server)


def video_kept(program, directory):
    """A job past its time, and directories that are no job."""
    server = Videos(program, directory, "--ttl", "1")
    job = server.job()
    server.ended(VIDEOS, job)
    deadline = time.monotonic() + 30
    while not server.state(job).startswith("404"):
        assert time.monotonic() < deadline
        time.sleep(0.1)
    out = f"later: {server.state(job)}\nfiles: {server.files()}\n"
    server.end()
    out += media.quiet(server)
    for name, text in (("video_" + 24 * "a", "{"), ("other", "")):
        Path(server.root, name).mkdir()
        Path(server.root, name, "job.json").write_text(text, encoding="utf-8")
    server = Videos(program, directory)
    out += f"files: {server.files()}\n"
    # Nothing keeps a second server from the same root.
    other = Videos(program, directory)
    out += f"a second server: {other.state(job)} files: {other.files()}\n"
    other.end()
    server.end()
    return out + media.quiet(server) + "--- the second\n" + media.quiet(other)


def video_manifest(program, directory):
    server = Videos(program, directory, "--manifest", f"{directory}/a file")
    server.ended(VIDEOS, server.job())
    server.end()
    return media.quiet(server)


def scenarios(program, hip):
    yield "image loads", image_loads, (program,)
    yield (f"video loads ({'HIP' if hip else 'CPU'})", video_loads,
           (program, hip))
    if not services.POSIX:
        # No signal asks a server to stop there.
        return
    yield "image starts", image_starts, (program,)
    yield "image requests", image_requests, (program,)
    for path in (GENERATE, SDAPI + "txt2img"):
        yield f"image cancel {path}", image_cancel, (program, path)
        yield f"image device lost {path}", image_lost, (program, path)
    yield "image full", image_full, (program,)
    for task in ("wait", "hold"):
        yield f"image stop during '{task}'", image_stop, (program, task)
    if hip:
        yield "video jobs", video_jobs, (program,)
        yield "video device lost", video_lost, (program,)
        yield "video queue", video_queue, (program,)
        for task in ("wait", "hold"):
            yield f"video stop during '{task}'", video_stop, (program, task)
        yield "video kept", video_kept, (program,)
        yield "video manifest", video_manifest, (program,)


def run(work, args, base, number):
    """Runs a scenario in a directory of its own."""
    directory = os.path.join(base, str(number))
    for name in ("model", "undeclared", "no edits", "refused", "unknown",
                 "incomplete", "silent", "broken", "odd"):
        Path(directory, name).mkdir(parents=True)
    for name in (*(f"{name}.safetensors" for name in ADAPTERS), "a file"):
        Path(directory, name).touch()
    return masked(work(*args, directory), directory)


def main():
    program = os.path.abspath(sys.argv[1])
    with tempfile.TemporaryDirectory() as directory:
        with ThreadPoolExecutor(6) as pool:
            results = [(name, pool.submit(run, work, args, directory, number))
                       for number, (name, work, args) in enumerate(
                           scenarios(program, "--hip" in sys.argv))]
            try:
                actual = {name: result.result() for name, result in results}
            finally:
                pool.shutdown(wait=False, cancel_futures=True)
                for process in services.Server.running:
                    process.kill()
    return services.compare(actual, GOLDEN)


if __name__ == "__main__":
    sys.exit(main())
