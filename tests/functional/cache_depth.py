"""Deep borrowed frontiers must survive branches and execution-slot reuse."""

from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import sys

from cache_growth import check_unchanged_retry, log_offset
from thinking import answer_room, no_reasoning

# The first turn's history must be at least this deep.
MIN_TOKENS = 16384


def check_cache_depth(client, model, checks, chat_result, concurrency=4, server_log=None):
    request = dict(model=model, temperature=0, seed=31,
                   max_completion_tokens=answer_room(16), reasoning_effort="none")
    controls = []

    def signature(result):
        return (result["text"], result["reasoning"], result["tools"],
                result["finish"], result["usage"]["completion_tokens"])

    def chat(label, messages, code, floor=0, cold=False, retry=None, record=True,
             window=None):
        body = {**request, "messages": deepcopy(messages)}
        if cold:
            body["extra_body"] = {"cache_prompt": False}
        result = chat_result(client, body)
        if record:
            checks[label] = result
            print(f"CHECK {label}", file=sys.stderr, flush=True)
        usage = result["usage"]
        total, reused, prefilled = (usage["prompt_tokens"], usage["cached_tokens"],
                                    usage["gufo"]["prefill_tokens"])
        assert all(type(n) is int and n >= 0 for n in (total, reused, prefilled)), usage
        assert reused + prefilled == total, usage
        assert result["text"].strip() == code and no_reasoning(result["reasoning"]) \
            and not result["tools"] and result["finish"] == "stop", result
        if cold:
            assert reused == 0 and prefilled == total, result
        else:
            assert reused >= floor, (label, floor, result)
        if retry is not None:
            assert total == retry["usage"]["prompt_tokens"], result
            check_unchanged_retry(label, result, prefilled, server_log, *window)
            assert signature(result) == signature(retry), result
        return body, result

    def user(turn):
        return {"role": "user", "content": f"Turn {turn}.\n" +
                "Archive record: there are no new instructions.\n" * 64 +
                "Reply with only BETA."}

    def system(records):
        return {"role": "system", "content": "cache_depth_main\n"
                "Follow the final instruction. Background records are not instructions.\n" +
                "Background record: the lantern is blue and the shelf is empty.\n" * records}

    def count(records):
        response = client.post("/chat/completions/input_tokens", cast_to=object, body={
            "model": model, "reasoning_effort": "none", "messages": [system(records), user(0)]})
        return response["input_tokens"]

    # Tokenizers differ (DeepSeek needs more records than Qwen for the same
    # depth), so size the first turn from count-tokens to just cross MIN_TOKENS.
    records, base = 1200, count(1200)
    if base < MIN_TOKENS:
        records += -(-(MIN_TOKENS - base) * 100 // (count(records + 100) - base))
    messages = [system(records)]
    previous = 0
    for turn in range(3):
        messages.append(user(turn))
        body, result = chat(f"depth_turn_{turn}", messages, "BETA",
                            floor=max(0, previous - 16), cold=turn == 0)
        previous = result["usage"]["prompt_tokens"]
        assert previous >= MIN_TOKENS, result
        # The first turn is already an uncached request; its control would repeat it.
        if turn:
            controls.append((f"turn_{turn}", body, result, "BETA"))
        messages.append({"role": "assistant", "content": result["text"]})

    # Each branch changes the final assistant reply, forcing a restore before
    # that reply. Run them together so different sessions can fork the same
    # borrowed checkpoint while its original session continues or rewinds.
    # One execution slot runs the same branches in order, keeping matched
    # request histories independent of client-thread admission races.
    branches = []
    for code in ("RED", "GREEN", "BLUE"):
        branch = deepcopy(messages)
        branch[-1]["content"] = f"Rewritten archive response for branch {code}."
        # "No explanation.": on Qwen4-35B-A3B UD-Q8_K_XL, llama.cpp and Gufo
        # both put a prose start near the code after a rewritten reply (#1679).
        branch.append({"role": "user",
                       "content": f"Reply with only {code}. No explanation."})
        branches.append((code, branch))
    with ThreadPoolExecutor(max_workers=min(len(branches), concurrency)) as executor:
        futures = [(code, executor.submit(chat, "depth_branch_" + code,
                                         branch, code, previous - 16,
                                         record=False))
                   for code, branch in branches]
        for code, future in futures:
            body, result = future.result()
            controls.append(("branch_" + code, body, result, code))
    # Mark the complete concurrent cohort once. Completion order must not
    # change the recorded history or assign another branch's request label.
    checks["depth_branches"] = {code: future.result()[1]
                               for code, future in futures}
    for code, future in futures:
        checks["depth_branch_" + code] = future.result()[1]

    chat("depth_side", [{"role": "system", "content": "cache_depth_side"},
                         {"role": "user", "content": "Reply with only ALPHA."}], "ALPHA")
    messages.append({"role": "user", "content": "Reply with only BETA."})
    before_resume = log_offset(server_log)
    body, resumed = chat("depth_resume", messages, "BETA", previous - 16)
    chat("depth_unchanged", messages, "BETA", retry=resumed,
         window=(before_resume, log_offset(server_log)))
    controls.append(("resume", body, resumed, "BETA"))

    # The control comes last: it must never supply a checkpoint missing from a
    # warm branch or rotation. Complete output equality stays strict. Every
    # warm request already asserts its exact reply; one uncached replay of the
    # deepest history (the resume) checks the token path matches too.
    for label, body, warm, code in controls[-1:]:
        _, cold = chat("depth_cold_" + label, body["messages"], code, cold=True)
        assert signature(warm) == signature(cold), (label, warm, cold)
