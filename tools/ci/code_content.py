"""What of a source file can change a model's speed, for check-benchmarks-fresh.py.

`same_content` says whether two versions of a file differ only in comments,
spacing, test registration or descriptions. It errs on the side of a change:
a file it can't read, a type it doesn't know, a new manifest field or a moved
line break counts as one.
"""

import json
import re
from pathlib import PurePosixPath

# Fields that no build or runtime code of a model depends on. Any other field counts.
IGNORED_FIELDS = {
    "extension.json": {"docs", "functional", "test_labels", "tests"},
    "library.json": {"checks", "purpose"},
}
CPP_SUFFIXES = {".c", ".cc", ".cpp", ".h", ".hip", ".hpp", ".inc"}
# Commands that only register a test or describe one.
CMAKE_TEST_COMMANDS = {"add_test", "set_tests_properties"}

# Numbers come before character literals, so the separator in 1'000 opens none.
CPP_TOKEN = re.compile(
    r'(?P<keep>R"(?P<raw>[^ ()\\\t\r\n]{0,16})\([\s\S]*?\)(?P=raw)"'
    r'|\b\d[\w.\']*'
    r'|"(?:\\[\s\S]|[^"\\\n])*"'
    r"|'(?:\\[\s\S]|[^'\\\n])*')"
    r'|(?P<comment>//[^\n]*|/\*[\s\S]*?\*/)'
    r'|(?P<space>[^\S\n]+)')
CMAKE_TOKEN = re.compile(
    r'(?P<comment>#\[(?P<level>=*)\[[\s\S]*?\](?P=level)\]|#[^\n]*)'
    r'|(?P<keep>\[(?P<literal>=*)\[[\s\S]*?\](?P=literal)\]|"(?:\\[\s\S]|[^"\\])*"|\\[\s\S])'
    r'|(?P<space>\s+)|(?P<word>\w+)|(?P<other>[\s\S])')


class Unreadable(ValueError):
    """The content can't be compared, so the file counts as changed."""


def _cpp(text):
    if re.search(r"//[^\n]*\\[^\S\n]*\n", text):
        raise Unreadable("a line comment continues on the next line")
    plain = CPP_TOKEN.sub(lambda m: m["keep"] or " ", text)
    # Line breaks end preprocessor directives, so they stay; blank lines go.
    lines = (line.strip() for line in plain.split("\n"))
    return [line for line in lines if line]


def _cmake(text):
    tokens = []
    for match in CMAKE_TOKEN.finditer(text):
        if match["comment"] or match["space"]:
            if tokens and tokens[-1] != " ":
                tokens.append(" ")
        else:
            tokens.append(match[0])
    kept, depth, skipping = [], 0, False
    for index, token in enumerate(tokens):
        if depth == 0 and token.lower() in CMAKE_TEST_COMMANDS:
            following = next((t for t in tokens[index + 1:index + 3] if t != " "), None)
            skipping = following == "("
        if not skipping and not (token == " " and kept[-1:] in ([], [" "])):
            kept.append(token)
        depth += (token == "(") - (token == ")")
        if token == ")" and depth == 0:
            skipping = False
    if depth:
        raise Unreadable("unbalanced parentheses")
    return "".join(kept).strip()


def _unique(pairs):
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise Unreadable("a field appears twice")
    return fields


def content(path, raw):
    """The part of a file that counts, in a form that compares with `==`."""
    text = raw.decode("utf-8").replace("\r\n", "\n")
    name = PurePosixPath(path).name
    if name in IGNORED_FIELDS:
        manifest = json.loads(text, object_pairs_hook=_unique)
        if not isinstance(manifest, dict):
            raise Unreadable("not an object")
        return json.dumps({k: v for k, v in manifest.items() if k not in IGNORED_FIELDS[name]},
                          sort_keys=True)
    if PurePosixPath(path).suffix in CPP_SUFFIXES:
        return _cpp(text)
    if name == "CMakeLists.txt" or name.endswith(".cmake"):
        return _cmake(text)
    raise Unreadable("unknown file type")


def same_content(path, before, after):
    """Whether a changed file still builds the same thing; added and deleted files don't."""
    if before is None or after is None:
        return False
    try:
        return content(path, before) == content(path, after)
    except ValueError:  # Unreadable, JSON and UTF-8 errors
        return False
