"""Records the transcripts video_jobs_scenario_test expects.

The test run with --record prints each scenario's transcript instead of
checking it: a `SCENARIO <name>` line, then one `LINE <hex>` line per
transcript line. This writes them as video_jobs_expected.inc:

    ./build/cpu-test/video_jobs_scenario_test --record > transcripts.txt
    python3 tests/serving/vision/record_transcripts.py transcripts.txt \
        tests/serving/vision/video_jobs_expected.inc

Re-record only for an intended change, and list the changed lines in the
pull request. "handover from C++" must stay as the C++ service recovered
its own store.
"""
import re
import sys

HEADER = """// Transcripts video_jobs_scenario_test expects, written by
// tests/serving/vision/record_transcripts.py from the test run with --record.
// They were first recorded when they matched those of the frozen C++ video
// job service, before it was retired.
"""


def literal(data: bytes) -> str:
    out = '"'
    for b in data:
        c = chr(b)
        if c == '"':
            out += '\\"'
        elif c == "\\":
            out += "\\\\"
        elif c == "\n":
            out += "\\n"
        elif 0x20 <= b < 0x7F:
            out += c
        else:
            out += "\\%03o" % b
    return out + '"'


def main(printed: str, target: str) -> None:
    scenarios: list[tuple[str, list[bytes]]] = []
    for line in open(printed):
        kind, _, rest = line.rstrip("\n").partition(" ")
        if kind == "SCENARIO":
            scenarios.append((rest, []))
        elif kind == "LINE":
            scenarios[-1][1].append(bytes.fromhex(rest))
    with open(target, "w") as f:
        f.write(HEADER + "// clang-format off\n")
        names = []
        for name, lines in scenarios:
            array = "k" + "".join(w.capitalize() for w in re.split(r"\W+", name))
            names.append((name, array))
            f.write("const std::string_view %s[] = {\n" % array)
            for data in lines:
                f.write("    std::string_view(%s, %d),\n" % (literal(data), len(data)))
            f.write("};\n")
        f.write(
            "const std::pair<std::string_view, std::span<const std::string_view>>"
            " kTranscripts[] = {\n"
        )
        for name, array in names:
            f.write('    {"%s", %s},\n' % (name, array))
        f.write("};\n// clang-format on\n")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
