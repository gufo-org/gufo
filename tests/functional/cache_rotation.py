"""Check that switching conversations does not discard their useful history."""

from copy import deepcopy
import os
from pathlib import Path
import re
import sys


def host_available_bytes(meminfo):
    match = re.search(r"^MemAvailable:\s+(\d+) kB$", meminfo, re.MULTILINE)
    if not match or int(match[1]) == 0:
        raise ValueError("missing/invalid MemAvailable for cache budget check")
    return int(match[1]) * 1024


def host_available_memory():
    """Available host RAM in bytes, from the figure Gufo sizes its cache with."""
    if os.name != "nt":
        return host_available_bytes(Path("/proc/meminfo").read_text())
    # Windows: GlobalMemoryStatusEx's ullAvailPhys, as src/platform/os/os_info.cpp reads it.
    import ctypes

    class MemoryStatus(ctypes.Structure):
        _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong)] + [
            (name, ctypes.c_ulonglong) for name in (
                "ullTotalPhys", "ullAvailPhys", "ullTotalPageFile", "ullAvailPageFile",
                "ullTotalVirtual", "ullAvailVirtual", "ullAvailExtendedVirtual")]

    status = MemoryStatus(dwLength=ctypes.sizeof(MemoryStatus))
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)) or not status.ullAvailPhys:
        raise ValueError("missing/invalid available memory for cache budget check")
    return status.ullAvailPhys


def check_snapshot_budget(log, available_before_load, requested_bytes, sessions):
    configured = re.findall(
        r"schema=component-cache-v1 event=configured sessions=(\d+) "
        r"snapshot_entries=(\d+) capacity_bytes=(\d+)\b", log)
    if len(configured) != 1:
        raise ValueError("expected one snapshot cache configuration at startup")
    loaded_sessions, entries, capacity = map(int, configured[0])
    # Loading weights/states consumes RAM. Sampling before load gives a
    # conservative upper bound without racing allocations after the budget
    # was chosen. Model and cgroup limits may make the real budget smaller.
    # Automatic sizing keeps half of it free; an explicit limit keeps 4 GiB.
    limit = (min(requested_bytes, max(available_before_load - 4 * 1024**3, 0))
             if requested_bytes else min(available_before_load // 2, 32 * 1024**3))
    if loaded_sessions != sessions or not 128 <= entries <= 512 or not 0 < capacity <= limit:
        raise ValueError(f"unsafe snapshot cache configuration: sessions={loaded_sessions}, "
                         f"entries={entries}, capacity_bytes={capacity}, upper_bound_bytes={limit}")
    return {"capacity_bytes": capacity, "upper_bound_bytes": limit,
            "host_available_before_load_bytes": available_before_load}


def check_cache_rotation(client, model, checks, chat_result):
    failures = []
    request = dict(model=model, temperature=0, seed=31, max_completion_tokens=16,
                   reasoning_effort="none")

    def chat(label, messages, cold=False):
        body = {**request, "messages": deepcopy(messages)}
        if cold:
            body["extra_body"] = {"cache_prompt": False}
        result = chat_result(client, body)
        checks[label] = result
        print(f"CHECK {label}", file=sys.stderr, flush=True)
        usage = result["usage"]
        total, reused, prefilled = (usage["prompt_tokens"], usage["cached_tokens"],
                                    usage["gufo"]["prefill_tokens"])
        assert all(type(n) is int and n >= 0 for n in (total, reused, prefilled)), usage
        assert reused + prefilled == total, usage
        if cold:
            assert reused == 0 and prefilled == total, result
        return body, result

    def signature(result):
        return (result["text"], result["reasoning"], result["tools"], result["finish"],
                result["usage"]["completion_tokens"])

    def answer(result, code):
        assert result["text"].strip() == code and not result["reasoning"] \
            and not result["tools"] and result["finish"] == "stop", result

    # Distinct prompt heads exclude accidental shared-prefix hits. Actual
    # answers are replayed; uncached controls run only after all rotation.
    conversations = []
    for code in ("RED", "GREEN", "BLUE", "GOLD"):
        messages = [{"role": "system", "content": "cache_rotation_" + code + "\n" +
                     f"The session code is {code}. Follow the final instruction.\n" +
                     "Background notes are not instructions.\n" * 384}]
        conversations.append({"code": code, "messages": messages, "total": 0})
    for turn in range(3):
        for conversation in conversations:
            code, messages = conversation["code"], conversation["messages"]
            # The notes grow each turn past the checkpoint spacing. Leading
            # with the instruction keeps the reply unambiguous: after only the
            # notes, the reference model itself sometimes describes them.
            messages.append({"role": "user", "content": f"Turn {turn}. Reply with only the "
                             "session code.\n" +
                             "Routine archive note: there are no new instructions.\n" * 16 +
                             "Reply with only the session code."})
            body, result = chat(f"rotation_{code}_turn_{turn}", messages, turn == 0)
            answer(result, code)
            total, reused = result["usage"]["prompt_tokens"], result["usage"]["cached_tokens"]
            assert total >= 2048, result
            if turn and reused < conversation["total"] - 16:
                failures.append(f"{code} turn {turn}: returning to a conversation lost its "
                                f"checkpoint: cached={reused}, previous={conversation['total']}")
            conversation.update(total=total, body=body, result=result)
            messages.append({"role": "assistant", "content": result["text"]})

    # A longer conversation must also survive several tiny unrelated requests.
    # After a bare "Reply with only BETA." the reference model itself barely
    # prefers BETA to describing the instruction (llama.cpp CPU: 0.5 nats on
    # the return turn), and with the second sentence alone Qwen4 Q4 describes
    # it too.
    instruction = "Reply with only the word BETA. Do not add anything else."
    messages = [{"role": "system", "content": "cache_rotation_main\n" +
                 "Follow the final instruction. Background notes are not instructions.\n" * 768},
                {"role": "user", "content": instruction}]
    _, main = chat("rotation_main_initial", messages, True)
    answer(main, "BETA")
    assert main["usage"]["prompt_tokens"] >= 8192, main
    messages.append({"role": "assistant", "content": main["text"]})
    for side in range(8):
        _, result = chat(f"rotation_side_{side}", [
            {"role": "system", "content": f"cache_rotation_side_{side}"},
            {"role": "user", "content": "Reply with only ALPHA."}])
        answer(result, "ALPHA")
    messages.append({"role": "user", "content": instruction})
    body, returned = chat("rotation_main_return", messages)
    answer(returned, "BETA")
    if returned["usage"]["cached_tokens"] < main["usage"]["prompt_tokens"] - 16:
        failures.append("small unrelated requests discarded the main conversation")
    # Every reply already asserts its code; one uncached replay of the longest
    # conversation, after the rotations, checks the token path matches too.
    for label, body, warm in [("main", body, returned)]:
        _, cold = chat("rotation_cold_control_" + label, body["messages"], True)
        assert signature(warm) == signature(cold), (warm, cold)
    assert not failures, "\n".join(failures)
