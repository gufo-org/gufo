#!/usr/bin/env python3
"""Records what the official joint_schema_model.py makes of tests/request_test.cpp's requests.

A byte tokenizer stands in for the real one, so the test needs no model: the
prompt is text and the spans are byte offsets.

  make_request_goldens.py DIRECTORY_OF_joint_schema_model.py > tests/goldens/requests.json
"""
import json
import sys
from types import SimpleNamespace

sys.path.insert(0, sys.argv[1])
import joint_schema_model as official  # noqa: E402
import torch  # noqa: E402


def tokenizer(text, add_special_tokens=False):
    return SimpleNamespace(input_ids=list(text.encode()))


def noul(**extra):
    return {"type": "noul", **extra}


STATE = {"z": 1, "a": [True, None, "caf\u00e9 \"q\"\n\t\u0001\u007f/"], "\u00e9": {"b": {}, "a": []}}
CHOICE = {"type": "choice", "instructions": "Pick.", "criteria": {
    "zebra": "Striped.", "apple": None, "Mango": {"sweet": True, "acid": 0.5}, "10": "", "9": ["x"]}}
REQUESTS = [
    ({"model": "m", "state": "plain text <|im_end|> \u4f60\u597d", "questions": {"ok": noul(instructions="Is it?")}}, 16384),
    ({"model": "m", "state": STATE, "questions": {
        "a": noul(), "b": noul(instructions=""), "c": noul(instructions=0), "d": noul(instructions=[]),
        "e": noul(instructions={"z": 1, "b": "x"}, criteria={"true": "Yes!", "other": 1}),
        "f": noul(instructions=False, criteria={"false": None}), "g": noul(criteria=[])}}, 16384),
    ({"model": "m", "state": [], "questions": {"pick": CHOICE, "level": {
        "type": "score", "criteria": ["none", None, {"b": 1, "a": 2}, 3.0]}}}, 16384),
    ({"model": "m", "state": None, "questions": {"s": {"type": "score", "criteria": {"low": "x", "high": "y"}}}}, 16384),
    ({"model": "m", "state": "0123456789" * 40, "questions": {"ok": noul(instructions="Cut?")}}, 700),
    ({"model": "m", "state": "x", "questions": {"ok": noul(instructions="Too long?")}}, 100),
]
# Kept as text: the number tokens matter.
NUMBERS = ('{"model":"m","state":[0,-0,1,1.0,-0.0,1e5,1E+2,100000000000000000000000,1e15,1e16,123456789012345678.0,'
           '0.1,0.0001,0.00001,1.5e-7,12345.678,1e300,5e-324,3.14159265358979323846],'
           '"questions":{"n":{"type":"noul","instructions":2.50}}}')
INVALID = [
    {"model": "m", "questions": {"q": noul()}},
    {"model": 1, "state": "", "questions": {"q": noul()}},
    {"model": "m", "state": ""},
    {"model": "m", "state": "", "questions": {}},
    {"model": "m", "state": "", "questions": []},
    {"model": "m", "state": "", "questions": {"q": {"type": "bool"}}},
    {"model": "m", "state": "", "questions": {"q": {"type": "choice"}}},
    {"model": "m", "state": "", "questions": {"q": {"type": "score", "criteria": []}}},
]
LOGITS = [[0.25, -1.5], [3.0, 3.0, -2.0, 0.125, 3.0], [-0.5, 1.75, 2.0, -4.0], [12.0, -20.0]]


def encoded(text, maximum):
    record = json.loads(text)
    out = {"request": text, "max_tokens": maximum}
    try:
        result = official.encode_record(tokenizer, record, max_length=maximum)
    except ValueError as error:
        return out | {"error": str(error)}
    questions = [{"id": q.question_id, "type": q.question_type, "instructions": q.question_span,
                  "options": q.option_spans, "option_ids": q.option_ids} for q in result.questions]
    # Every logit row above that has as many options as the question.
    logits = [next(row for row in LOGITS if len(row) == len(q.option_ids)) if len(q.option_ids) != 2
              else LOGITS[0 if i % 2 else 3] for i, q in enumerate(result.questions)]
    answers = {q.question_id: official.systemone_answer(record["questions"][q.question_id], dict(zip(
        q.option_ids, torch.tensor(row, dtype=torch.float32).softmax(-1).tolist())))
        for q, row in zip(result.questions, logits)}
    response = {"model": record["model"], "answers": answers,
                "usage": {"input_tokens": len(result.input_ids), "output_tokens": 0}}
    return out | {"prompt": bytes(result.input_ids).decode(), "questions": questions, "logits": logits,
                  "response": json.dumps(response, ensure_ascii=False, separators=(",", ":"))}


def refused(record):
    try:
        official.systemone(None, None, record)
    except ValueError as error:
        return {"request": json.dumps(record), "error": str(error)}
    raise AssertionError(record)


def main():
    cases = [encoded(json.dumps(record, ensure_ascii=False), maximum) for record, maximum in REQUESTS]
    cases.append(encoded(NUMBERS, 16384))
    json.dump({"encoded": cases, "invalid": [refused(record) for record in INVALID]},
              sys.stdout, ensure_ascii=False, indent=1)
    print()


main()
