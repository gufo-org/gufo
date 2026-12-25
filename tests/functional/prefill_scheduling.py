"""A small request must make progress beside a longer cold prefill."""

from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import threading

from progress import ProgressTrace
from stream_start import cold_prompt
from thinking import answer_room, reasons_when_off


def check_prefill_scheduling(client, model, checks, chat_result, width, context):
    assert width >= 2 and context >= 16384, "use --sessions 2 --context 32768 or larger"
    common = dict(model=model, temperature=0, seed=31, top_p=1,
                  max_completion_tokens=answer_room(8), presence_penalty=0, frequency_penalty=0,
                  reasoning_effort="none", extra_body={
                      "top_k": 0, "min_p": 0, "repeat_penalty": 1,
                      "cache_prompt": False, "return_progress": True,
                      "chat_template_kwargs": {"enable_thinking": False}})
    short = {**deepcopy(common), "messages": [
        {"role": "user", "content": "What is 2 + 2? Reply only the digit."}]}
    # Twice side by side: a prompt alone takes the runner's widest passes until
    # requests have run together.
    with ThreadPoolExecutor(max_workers=2) as pool:
        control, peer = pool.map(lambda _: chat_result(client, short, True), range(2))
    checks["prefill_short_control"] = control
    checks["prefill_short_peer"] = peer
    for key in ("text", "reasoning", "tools", "finish"):
        assert peer[key] == control[key], (key, control, peer)

    # The first positive progress event aligns arrival by work rather than
    # wall time. Keep a real multi-chunk prefill, without filling the context.
    long = {**deepcopy(common), "max_completion_tokens": 1, "messages": [
        {"role": "user", "content": cold_prompt("prefill_scheduling", min(context, 65536))}]}
    ready = threading.Event()
    lock = threading.Lock()
    trace = ProgressTrace(True)
    at_arrival = None
    at_output = None

    def long_progress(chunk):
        nonlocal at_arrival
        with lock:
            trace(chunk)
            if trace.updates:
                update = trace.updates[-1]
                if 0 < update["processed"] < update["total"] and at_arrival is None:
                    at_arrival = dict(update)
                    ready.set()

    def short_progress(chunk):
        nonlocal at_output
        # A model that still thinks with thinking off starts its output with
        # the thought: its first token, not the answer's, shows the overlap.
        if any(choice.delta.content or (reasons_when_off() and getattr(
                choice.delta, "reasoning_content", None)) for choice in chunk.choices):
            with lock:
                if at_output is None:
                    at_output = dict(trace.updates[-1])

    with ThreadPoolExecutor(max_workers=1) as pool:
        pending = pool.submit(chat_result, client, long, True, long_progress)
        assert ready.wait(120), "long prompt did not publish intermediate progress"
        result = chat_result(client, short, True, short_progress)
        completed = pending.result(timeout=180)

    # Mark the cohort on its owner thread; timing records still retain each
    # request and phase separately. Faster peers cannot hide a slow request.
    checks["prefill_overlap"] = {
        "short": result, "long": completed, "arrival": at_arrival, "first_output": at_output}
    for key in ("text", "reasoning", "tools", "finish"):
        assert result[key] == control[key], (key, control, result)
    assert result["text"].strip().rstrip(".") == "4", result
    assert at_output and at_output["processed"] < at_output["total"], (
        "short output waited for the entire peer prefill", at_output)
    for row in (control, result, completed):
        usage = row["usage"]
        assert usage["cached_tokens"] == 0, usage
        assert usage["gufo"]["prefill_tokens"] == usage["prompt_tokens"], usage
    assert completed["usage"]["completion_tokens"] == 1, completed
    assert trace.updates[-1]["processed"] == trace.updates[-1]["total"], trace.updates
