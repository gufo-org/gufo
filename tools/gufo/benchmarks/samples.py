"""samples/samples.json beside a benchmarks.json: what the benchmark run produced.

Recordings, speech and pictures, and for a decision model its examples: the
input, the questions and the answers the server returned. The limits here
keep a model's samples small enough to publish with the site; every text in
them is data, which a page must escape.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .core import KEY_RE

SAMPLES_SCHEMA = "gufo-benchmark-samples/1"
# The file each kind needs. A decision example has at most one, of either field.
SAMPLE_KINDS = {"transcription": "audio", "speech": "audio", "image": "image", "decision": None}
SAMPLE_SUFFIXES = {"audio": ".opus", "image": ".webp"}
# A model's samples are published with the site: keep them small.
SAMPLES_BUDGET = 4 << 20

EXAMPLE_SETS = ("standard", "custom")
MAX_CUSTOM_EXAMPLES = 6
MAX_QUESTIONS = 8
MAX_TITLE = 80  # characters, like the next four
MAX_INPUT = 2000
MAX_MEDIA_TEXT = 300
MAX_QUESTIONS_JSON = 4000
MAX_ANSWERS_JSON = 16000
# What the author of an example writes; the runner adds the rest.
EXAMPLE_FIELDS = {"id", "title", "input", "questions", "expected", "image", "audio", "media"}


def _text(value: Any, limit: int) -> bool:
    return isinstance(value, str) and 0 < len(value) <= limit


def _expected_problem(question: dict[str, Any], value: Any) -> str | None:
    kind, criteria = question.get("type"), question.get("criteria")
    if kind == "noul":
        return None if isinstance(value, bool) else "true or false"
    if kind == "choice" and isinstance(criteria, dict):
        return None if isinstance(value, str) and value in criteria else "one of the options"
    if kind == "score" and isinstance(criteria, list):
        valid = isinstance(value, int) and not isinstance(value, bool) and 0 <= value < len(criteria)
        return None if valid else "the number of a level, from 0"
    return "nothing: only noul, choice and score questions take one"


def example_problems(example: Any) -> list[str]:
    """Problems in what the author of a decision example wrote (its input, questions and expected answers)."""
    if not isinstance(example, dict):
        return ["must be an object"]
    problems = []
    if not isinstance(example.get("id"), str) or not KEY_RE.fullmatch(example["id"]):
        problems.append("id: letters, digits and . _ + -")
    for field, limit in (("title", MAX_TITLE), ("input", MAX_INPUT)):
        if not _text(example.get(field), limit):
            problems.append(f"{field}: 1 to {limit} characters")
    media = [k for k in SAMPLE_SUFFIXES if k in example]
    if len(media) > 1:
        problems.append("one picture or one recording, not both")
    if media and "media" not in example or "media" in example and not _text(example["media"], MAX_MEDIA_TEXT):
        problems.append(f"media: describe the picture or recording in 1 to {MAX_MEDIA_TEXT} characters")
    questions = example.get("questions")
    if (not isinstance(questions, dict) or not 0 < len(questions) <= MAX_QUESTIONS
            or not all(isinstance(q, dict) and isinstance(q.get("type"), str) for q in questions.values())):
        return problems + [f"questions: 1 to {MAX_QUESTIONS} named questions, each with a type"]
    if len(json.dumps(questions, ensure_ascii=False)) > MAX_QUESTIONS_JSON:
        problems.append(f"questions: over {MAX_QUESTIONS_JSON} characters of JSON")
    expected = example.get("expected", {})
    if not isinstance(expected, dict) or not set(expected) <= set(questions):
        return problems + ["expected: an answer per question name"]
    for name, value in expected.items():
        if wanted := _expected_problem(questions[name], value):
            problems.append(f"expected.{name}: {wanted}")
    return problems


def _answers_text(document: dict[str, Any] | None) -> bool:
    """Whether the document has a measured text request: then the model answers the text examples too."""
    return any(result.get("status") == "measured" and (result.get("params") or {}).get("workload") == "text"
               for suite in (document or {}).get("suites") or [] if suite.get("id") == "requests"
               for result in suite.get("results") or [])


def _decision_problems(sample: dict[str, Any], runs: Any, answers_text: bool) -> list[str]:
    """Problems in a stored decision example beyond its files."""
    problems = example_problems(sample)
    if sample.get("set") not in EXAMPLE_SETS:
        problems.append(f"set: one of {', '.join(EXAMPLE_SETS)}")
    # Nothing measured, no run: a model that declines every request has none to name.
    declined = "unsupported" in sample and "run" not in sample
    if runs is not None and not declined and sample.get("run") not in runs:
        problems.append(f"run: {sample.get('run')!r} is no run of benchmarks.json; run the `requests` table again")
    if "unsupported" in sample:
        if not _text(sample["unsupported"], MAX_MEDIA_TEXT) or "answers" in sample:
            problems.append("unsupported: a reason, without answers")
        elif "media" not in sample and (sample.get("set") != "standard" or answers_text):
            problems.append("unsupported: for an example with a picture or recording, or a standard one of a model "
                            "that answers no text request")
        return problems
    answers, questions = sample.get("answers"), sample.get("questions")
    if not isinstance(answers, dict) or not isinstance(questions, dict) or set(answers) != set(questions):
        problems.append("answers: the server's answer to each question")
    elif len(json.dumps(answers, ensure_ascii=False)) > MAX_ANSWERS_JSON:
        problems.append(f"answers: over {MAX_ANSWERS_JSON} characters of JSON")
    return problems


def samples_problems(model_dir: Path, document: dict[str, Any] | None = None,
                     registry: dict[str, Any] | None = None) -> list[str]:
    """samples/: a valid samples.json naming every file there, compressed, within the size budget.

    With the model's `document`, each decision example names one of its runs;
    with the `registry` too, the examples its category requires are there
    once the model has a run.
    """
    folder = model_dir / "samples"
    runs = (document or {}).get("runs") if document is not None else None
    category = ((document or {}).get("model") or {}).get("category")
    profile = ((registry or {}).get("profiles") or {}).get(category) or {}
    required = profile.get("examples", []) if runs else []
    missing = "samples/samples.json: lacks the standard examples {}; run the `requests` table without --no-samples"
    if not folder.exists():
        return [missing.format(", ".join(required))] if required else []
    manifest_path = folder / "samples.json"
    if not manifest_path.exists():
        return ["samples/: no samples.json"]
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except ValueError as error:
        return [f"samples/samples.json: not JSON: {error}"]
    if not isinstance(manifest, dict) or manifest.get("schema") != SAMPLES_SCHEMA:
        return [f"samples/samples.json: schema must be {SAMPLES_SCHEMA!r}"]
    problems, named, ids = [], set(), set()
    samples = [s if isinstance(s, dict) else {} for s in manifest.get("samples") or []]
    for index, sample in enumerate(samples):
        at = f"samples/samples.json samples[{index}]"
        kind = sample.get("kind")
        if kind not in SAMPLE_KINDS:
            problems.append(f"{at}.kind: one of {sorted(SAMPLE_KINDS)}")
            continue
        if not isinstance(sample.get("id"), str) or sample["id"] in ids:
            problems.append(f"{at}.id: a unique string")
        ids.add(sample.get("id"))
        if kind == "decision":
            problems += [f"{at}.{problem}" for problem in _decision_problems(sample, runs, _answers_text(document))]
        fields = [SAMPLE_KINDS[kind]] if SAMPLE_KINDS[kind] else [k for k in SAMPLE_SUFFIXES if k in sample]
        for field in fields:
            name = sample.get(field)
            if not isinstance(name, str) or "/" in name or not name.endswith(SAMPLE_SUFFIXES[field]):
                problems.append(f"{at}.{field}: a file name in samples/ ending {SAMPLE_SUFFIXES[field]}")
                continue
            named.add(name)
            if not (folder / name).is_file():
                problems.append(f"{at}.{field}: samples/{name} does not exist")
        words = sample.get("words", [])
        if not (isinstance(words, list) and all(
                isinstance(w, dict) and isinstance(w.get("text"), str) and isinstance(w.get("t"), (int, float))
                for w in words)):
            problems.append(f"{at}.words: a list of {{text, t}} captions")
    examples = [s for s in samples if s.get("kind") == "decision"]
    absent = [i for i in required if not any(s.get("id") == i and s.get("set") == "standard" for s in examples)]
    if absent:
        problems.append(missing.format(", ".join(absent)))
    if sum(s.get("set") == "custom" for s in examples) > MAX_CUSTOM_EXAMPLES:
        problems.append(f"samples/samples.json: at most {MAX_CUSTOM_EXAMPLES} custom examples")
    extra = sorted(p.name for p in folder.iterdir() if p.name != "samples.json" and p.name not in named)
    if extra:
        problems.append(f"samples/: files no sample names: {', '.join(extra)}")
    size = sum(p.stat().st_size for p in folder.iterdir() if p.is_file())
    if size > SAMPLES_BUDGET:
        problems.append(f"samples/: {size / 2 ** 20:.1f} MiB, over the {SAMPLES_BUDGET >> 20} MiB budget")
    return problems
