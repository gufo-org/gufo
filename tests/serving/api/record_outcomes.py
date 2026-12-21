"""Records the outcomes a request test pins.

A request test run with --record prints its outcomes instead of checking
them: one `EDGE <hex>` line per fixed edge body, in order, and one
`CLASS <count> <hex>` line per class of generated outcomes, and a
`DIGEST <hex>` line for those outcomes in full. This writes them
as the test's `<name>_expected.inc`:

    ./build/cpu-test/embedding_request_test --record > outcomes.txt
    python3 tests/serving/api/record_outcomes.py outcomes.txt \
        tests/serving/api/embedding_request_expected.inc

Re-record only for an intended change, and list the changed outcomes in the
pull request.
"""
import sys

HEADER = """// Outcomes the request test pins, written by
// tests/serving/api/record_outcomes.py run with --record. They were
// first recorded when they matched the frozen copy of the C++ handler the
// Rust decoder replaced, on every body, before that copy was retired.
"""

def literal(data: bytes) -> str:
    out = '"'
    for b in data:
        c = chr(b)
        if c == '"': out += '\\"'
        elif c == '\\': out += '\\\\'
        elif c == '\n': out += '\\n'
        elif 0x20 <= b < 0x7f: out += c
        else: out += '\\%03o' % b
    return out + '"'

def main(printed, target):
    edges, classes, digest = [], [], None
    for line in open(printed):
        kind, _, rest = line.rstrip('\n').partition(' ')
        if kind == 'EDGE':
            edges.append(bytes.fromhex(rest))
        elif kind == 'CLASS':
            count, _, name = rest.partition(' ')
            classes.append((int(count), bytes.fromhex(name)))
        elif kind == 'DIGEST':
            digest = rest
    if digest is None:
        sys.exit('no DIGEST line: run the test with --record')
    with open(target, 'w') as f:
        f.write(HEADER)
        f.write('// clang-format off\n')
        f.write('const std::string_view kEdgeOutcomes[] = {\n')
        for e in edges:
            f.write('    std::string_view(' + literal(e) + ', %d),\n' % len(e))
        f.write('};\n\n')
        f.write('const std::pair<std::string_view, int> kClasses[] = {\n')
        for count, name in classes:
            f.write('    {std::string_view(' + literal(name) + ', %d), %d},\n' % (len(name), count))
        f.write('};\n\n')
        f.write('constexpr std::uint64_t kGeneratedDigest = 0x%sULL;\n' % digest)
        f.write('// clang-format on\n')

if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
