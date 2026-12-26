#!/usr/bin/env python3
"""Check each component's C header against the Rust items that mirror it.

For every Rust component header src/**/<component>/include/gufo/*.h, this compares:
  - struct typedefs with their #[repr(C)] Rust struct: field names, order and
    types;
  - enum typedefs with their #[repr] Rust enum, if any: ordered (name, value)
    pairs, the C names without their common prefix;
  - function pointer typedefs with the Rust `type` of the same name;
  - #define and anonymous enum constants with any Rust const of the same name;
  - exported functions in both directions, with parameter and return types.
For IMPORTS, the functions Rust takes from C++, it compares the C++ header with
the `unsafe extern "C"` block that declares them again.

A Rust item mirrors a C typedef when it has the same name, when a `type` or
`pub use ... as` gives it that name, when its doc comment starts with the C name
in backticks, or when it sits where the C type does in a mirrored field or
parameter. Types compare after resolving aliases, Option<> and fn signatures.
An enum without a #[repr] Rust enum crosses as a raw integer: Rust takes it as
i32 or u32, which C enum fields and parameters always accept, and a Rust const
named after an enumerator's tail must hold its value. An opaque handle
without a Rust item crosses as void.
"""
from pathlib import Path
import re
import tomllib

ROOT = Path(__file__).resolve().parents[2]

# (header file name, C name) -> reason. The unit test fails on stale entries.
EXEMPT = {
    ('metrics.h', 'GufoMetricsWriteFn'):
        'gufo-metrics keeps it private as `WriteFn`; gufo_metrics_render compares it by signature',
}

# C++ header of functions that Rust calls -> the Rust file that declares them.
IMPORTS = {
    'src/serving/program/model/cpp/program_host.hpp': 'src/platform/ffi/rust_bundle/src/program.rs',
}

C_TYPES = {
    'uint8_t': 'u8', 'uint16_t': 'u16', 'uint32_t': 'u32', 'uint64_t': 'u64',
    'int8_t': 'i8', 'int16_t': 'i16', 'int32_t': 'i32', 'int64_t': 'i64',
    'size_t': 'usize', 'bool': 'bool', 'float': 'f32', 'double': 'f64',
    'int': 'i32', 'unsigned': 'u32', 'char': 'i8', 'void': 'c_void',
}
RUST_TYPES = {'c_int': 'i32', 'c_uint': 'u32', 'c_char': 'i8', 'c_float': 'f32', 'c_double': 'f64'}
INTEGERS = {'i32', 'u32'}


LEXEMES = re.compile(r'/\*.*?\*/|//[^\n]*|b?r(#*)".*?"\1|b?"(?:\\.|[^"\\])*"'
                     r"|b?'(?:\\u\{\w+\}|\\.|[^'\\])'", re.S)


def strip_comments(text):
    """Blank out comments and the brackets and semicolons in literals, keeping every offset."""
    def blank(match):
        if match.group().startswith('/'):
            return re.sub(r'[^\n]', ' ', match.group())
        return re.sub(r'[{}()\[\]<>;]', ' ', match.group())
    return LEXEMES.sub(blank, text)


def line_of(text, offset):
    return text.count('\n', 0, offset) + 1


def split_top(text, separator=','):
    """Split at separators outside (), <>, [] and {}."""
    parts, depth, current = [], 0, []
    text = text.replace('->', '\0')
    for char in text:
        if char in '(<[{':
            depth += 1
        elif char in ')>]}':
            depth -= 1
        if char == separator and depth == 0:
            parts.append(''.join(current))
            current = []
        else:
            current.append(char)
    parts.append(''.join(current))
    return [p.replace('\0', '->').strip() for p in parts if p.strip()]


def matching(text, start, open_char, close_char):
    """The index just past the bracket that closes the one at `start`."""
    depth = 0
    for index in range(start, len(text)):
        if text[index] == open_char:
            depth += 1
        elif text[index] == close_char:
            depth -= 1
            if depth == 0:
                return index + 1
    raise ValueError(f'unbalanced {open_char} at {start}')


def function_type(kind):
    """Split `fn(A, B) -> R` (Rust or this script's C spelling) into ([A, B], R)."""
    match = re.match(r'(?:unsafe )?(?:extern "C" )?fn\s*\(', kind)
    if not match:
        return None
    end = matching(kind, match.end() - 1, '(', ')')
    returns = re.fullmatch(r'\s*(?:->\s*(.+))?', kind[end:])
    if not returns:
        return None
    return rust_parameters(kind[match.end():end - 1]), (returns.group(1) or '()').strip()


def c_int_value(expression):
    expression = re.sub(r'\b(\d+)[uUlL]+\b', r'\1', expression)
    if not re.fullmatch(r'[\d\s()+\-*<>|x]+', expression):
        return None
    return int(eval(expression, {'__builtins__': {}}))  # noqa: S307 - digits and operators only


# ---------------------------------------------------------------- C headers


def c_type(text):
    """A C declaration's type in Rust spelling: `const uint8_t*` -> `*const u8`."""
    tokens = re.findall(r'\w+|\*', text)
    base, base_const, pointers = [], False, []
    for token in tokens:
        if token == 'const':
            if pointers:
                pointers[-1] = True
            else:
                base_const = True
        elif token == '*':
            pointers.append(False)
        elif token not in ('struct', 'enum'):
            base.append(token)
    name = ' '.join(base)
    name = {'unsigned int': 'unsigned'}.get(name, name)
    current = C_TYPES.get(name, name)
    pointee_const = base_const
    for pointer_const in pointers:
        current = ('*const ' if pointee_const else '*mut ') + current
        pointee_const = pointer_const
    if current == 'c_void':
        current = '()'
    return current


def c_declaration(text):
    """Split `const T* name[4]` into (name, Rust type)."""
    text = ' '.join(text.split())
    array = re.search(r'\[(\w+)\]\s*$', text)
    if array:
        text = text[:array.start()].strip()
    function = re.fullmatch(r'(.+?)\(\s*\*\s*(\w*)\s*\)\s*\((.*)\)', text)
    if function:
        parameters = ', '.join(c_parameters(function.group(3)))
        return function.group(2) or None, f'fn({parameters}) -> {c_type(function.group(1))}'
    match = re.fullmatch(r'(.*?[\s*])(\w+)', text)
    if not match or match.group(1).strip() in ('', 'const', 'struct', 'enum'):
        name, kind = None, c_type(text)
    else:
        name, kind = match.group(2), c_type(match.group(1))
    if array:
        kind = f'[{kind}; {array.group(1)}]'
    return name, kind


def c_parameters(text):
    text = text.strip()
    if text in ('', 'void'):
        return []
    return [c_declaration(p)[1] for p in split_top(text)]


def parse_enum_body(body):
    entries, value = [], 0
    for entry in split_top(body):
        name, _, expression = entry.partition('=')
        if expression.strip():
            value = c_int_value(expression.strip())
        entries.append((name.strip(), value))
        value = value + 1 if value is not None else None
    return entries


def parse_header(path):
    raw = path.read_text()
    text = strip_comments(raw)
    header = {'structs': {}, 'opaque': {}, 'enums': {}, 'fns': {}, 'constants': {}, 'exports': {}}

    def where(match):
        return f'{path}:{line_of(text, match.start())}'

    for match in re.finditer(r'^\s*#\s*define\s+(GUFO_\w+)\s+(.+)$', text, re.M):
        value = c_int_value(match.group(2).strip())
        if value is not None:
            header['constants'][match.group(1)] = (value, where(match))
    text = re.sub(r'^\s*#[^\n]*', '', text, flags=re.M)
    consumed = []
    for match in re.finditer(r'typedef\s+struct\s+(\w+)\s*\{(.*?)\}\s*(\w+)\s*;', text, re.S):
        fields = []
        for declaration in match.group(2).split(';'):
            first, *more = split_top(declaration) or ['']
            if first:
                fields.append(c_declaration(first))
                base = re.sub(r'\w+\s*(\[\w+\])?\s*$', '', first)
                fields += [c_declaration(f'{base} {name}') for name in more]
        header['structs'][match.group(3)] = (fields, where(match))
        consumed.append(match.span())
    for match in re.finditer(r'typedef\s+struct\s+(\w+)\s+(\w+)\s*;', text):
        header['opaque'][match.group(2)] = where(match)
        consumed.append(match.span())
    for match in re.finditer(r'typedef\s+enum\s+\w*\s*\{(.*?)\}\s*(\w+)\s*;', text, re.S):
        header['enums'][match.group(2)] = (parse_enum_body(match.group(1)), where(match))
        consumed.append(match.span())
    for match in re.finditer(r'(?<!typedef )\benum\s*\{(.*?)\}\s*;', text, re.S):
        for name, value in parse_enum_body(match.group(1)):
            header['constants'][name] = (value, where(match))
        consumed.append(match.span())
    for match in re.finditer(r'typedef\s+([^;(){}]+?)\(\s*\*\s*(\w+)\s*\)\s*\(([^;]*?)\)\s*;', text, re.S):
        header['fns'][match.group(2)] = (
            (c_parameters(match.group(3)), c_type(match.group(1))), where(match))
        consumed.append(match.span())
    rest = list(text)
    for start, end in consumed:
        rest[start:end] = ' ' * (end - start)
    rest = ''.join(rest)
    for match in re.finditer(r'([^;{}]*?)\b(gufo_\w+)\s*\(([^;]*?)\)\s*;', rest, re.S):
        header['exports'][match.group(2)] = (
            (c_parameters(match.group(3)), c_type(match.group(1))), f'{path}:{line_of(rest, match.start(2))}')
    return header


# ---------------------------------------------------------------- Rust crates


class Crate:
    def __init__(self, name, directory):
        self.name = name
        self.directory = directory
        self.items = {}    # name -> (kind, data, location); kind: struct, enum, alias, other
        self.mirrors = {}  # C name named by a doc comment -> Rust item name
        self.consts = {}   # name -> (expression, location)
        self.exports = {}  # name -> ((params, return), location)


def rust_parameters(text):
    types = []
    for parameter in split_top(text):
        name, colon, kind = parameter.partition(':')
        if colon and re.fullmatch(r'\s*(mut\s+)?\w+\s*', name) and not kind.startswith(':'):
            types.append(kind.strip())
        else:
            types.append(parameter.strip())
    return types


def rust_fields(body):
    fields = []
    for field in split_top(body):
        field = re.sub(r'#\[[^\]]*\]', '', field).strip()
        match = re.fullmatch(r'(?:pub(?:\([^)]*\))?\s+)?(\w+)\s*:\s*(.+)', field, re.S)
        if match:
            fields.append((match.group(1), match.group(2).strip()))
    return fields


def rust_variants(body, consts):
    variants, value = [], 0
    for variant in split_top(body):
        variant = re.sub(r'#\[[^\]]*\]', '', variant).strip()
        name, _, expression = variant.partition('=')
        if expression.strip():
            value = consts(expression.strip())
        variants.append((name.strip(), value))
        value = value + 1 if value is not None else None
    return variants


def parse_exports(crate, text, path, source, offset=None):
    """Record the exports in `text`, located in `source` at `offset` or where they appear."""
    for match in re.finditer(
            r'#\[unsafe\(no_mangle\)\]\s*(?:#\[[^\n]*\]\s*)*pub\s+(?:unsafe\s+)?extern\s+"C"\s+fn\s+(\w+)\s*\(',
            text):
        end = matching(text, match.end() - 1, '(', ')')
        returns = re.match(r'\s*->\s*([^{]+?)\s*(?:where\b[^{]*)?\{', text[end:])
        crate.exports[match.group(1)] = (
            (rust_parameters(text[match.end():end - 1]), returns.group(1) if returns else '()'),
            f'{path}:{line_of(source, match.start(1) if offset is None else offset)}')


def parse_crate(crate):
    for path in sorted((crate.directory / 'src').rglob('*.rs')):
        raw = path.read_text()
        text = strip_comments(raw)
        # Test modules export nothing that ships.
        for match in reversed(list(re.finditer(r'#\[cfg\(test\)\]\s*(?:#\[[^\n]*\]\s*)*mod\s+\w+\s*\{', text))):
            end = matching(text, match.end() - 1, '{', '}')
            text = text[:match.start()] + re.sub(r'[^\n]', ' ', text[match.start():end]) + text[end:]
        for match in re.finditer(
                r'^[ \t]*((?:#\[[^\n]*\]\s*)*)pub(?:\([^)]*\))?\s+(struct|enum)\s+(\w+)\s*([{;(])', text, re.M):
            kind, name = match.group(2), match.group(3)
            location = f'{path}:{line_of(text, match.start(3))}'
            repr_ = re.search(r'#\[repr\((\w+)\)\]', match.group(1))
            if repr_ and match.group(4) == '{':
                end = matching(text, match.end(4) - 1, '{', '}')
                crate.items[name] = (kind, (repr_.group(1), text[match.end(4):end - 1]), location)
            else:
                crate.items.setdefault(name, ('other', None, location))
            docs = re.search(r'((?:^[ \t]*(?:///[^\n]*|#\[[^\n]*\])\n)+)\Z', raw[:raw.rfind('\n', 0, match.start(2)) + 1]
                             if '\n' in raw[:match.start(2)] else '', re.M)
            if docs:
                first = re.search(r'///\s*`(Gufo\w+)`', docs.group(1))
                if first:
                    crate.mirrors[first.group(1)] = name
        for match in re.finditer(r'^(?:pub(?:\([^)]*\))?\s+)?type\s+(\w+)\s*=\s*([^;]+);', text, re.M):
            crate.items[match.group(1)] = (
                'alias', ' '.join(match.group(2).split()), f'{path}:{line_of(text, match.start(1))}')
        for match in re.finditer(r'\bpub(?:\([^)]*\))?\s+use\s+([\w:]+)\s+as\s+(\w+)\s*;', text):
            crate.items[match.group(2)] = ('alias', match.group(1), f'{path}:{line_of(text, match.start(2))}')
        for match in re.finditer(r'\bconst\s+(\w+)\s*:\s*[^=;]+=\s*([^;]+);', text):
            crate.consts[match.group(1)] = (' '.join(match.group(2).split()), f'{path}:{line_of(text, match.start(1))}')
        parse_exports(crate, text, path, text)
        for match in re.finditer(r'\bmacro_rules!\s*(\w+)\s*\{', text):
            body = text[match.end():matching(text, match.end() - 1, '{', '}') - 1]
            arm = re.match(r'\s*\((.*?)\)\s*=>\s*\{', body, re.S)
            if not arm or 'no_mangle' not in body:
                continue
            parameters = re.findall(r'\$(\w+):\w+', arm.group(1))
            template = body[arm.end():matching(body, arm.end() - 1, '{', '}') - 1]
            for use in re.finditer(rf'\b{match.group(1)}!\s*\((.*?)\)\s*;', text, re.S):
                expansion = template
                for parameter, argument in sorted(zip(parameters, split_top(use.group(1))), key=lambda p: -len(p[0])):
                    expansion = expansion.replace(f'${parameter}', argument)
                parse_exports(crate, expansion, path, text, use.start())
        for match in re.finditer(r'\bexport_free!\s*\{', text):
            body = text[match.end():matching(text, match.end() - 1, '{', '}') - 1]
            body = re.sub(r'#\[[^\]]*\]', '', body)
            for name, handle in re.findall(r'(\w+)\s*\(([^()]*)\)', body):
                crate.exports[name] = (([f'*mut {handle.strip()}'], '()'), f'{path}:{line_of(text, match.start())}')


class Workspace:
    def __init__(self, root):
        members = tomllib.loads((root / 'Cargo.toml').read_text())['workspace']['members']
        self.crates = {}
        for member in members:
            manifest = tomllib.loads((root / member / 'Cargo.toml').read_text())
            crate = Crate(manifest['package']['name'].replace('-', '_'), root / member)
            parse_crate(crate)
            self.crates[crate.name] = crate

    def find(self, name, crate, prefix=None):
        """The crate defining `name`, looked up from `crate`."""
        if prefix in self.crates and name in self.crates[prefix].items:
            return self.crates[prefix]
        if name in crate.items:
            return crate
        owners = [c for c in self.crates.values() if name in c.items]
        return owners[0] if len(owners) == 1 else None

    def const_value(self, expression, crate, seen=()):
        expression = expression.strip()
        path = re.fullmatch(r'(?:\w+::)*(\w+)', expression)
        if path and not path.group(1).isdigit():
            name = path.group(1)
            owners = [crate] + [c for c in self.crates.values() if c is not crate]
            for owner in owners:
                if name in owner.consts and name not in seen:
                    return self.const_value(owner.consts[name][0], owner, seen + (name,))
            return None
        cast = re.fullmatch(r'(.+?)\s+as\s+\w+', expression)
        if cast:
            return self.const_value(cast.group(1), crate, seen)
        return c_int_value(expression.replace('_', ''))

    def canonical(self, kind, crate, seen=()):
        """A Rust type with paths, aliases and Option<> resolved."""
        kind = ' '.join(kind.split())
        option = re.fullmatch(r'(?:[\w:]+::)?Option<(.+)>', kind)
        if option:
            return self.canonical(option.group(1).rstrip(', '), crate, seen)
        pointer = re.fullmatch(r'\*(const|mut) (.+)', kind)
        if pointer:
            return f'*{pointer.group(1)} {self.canonical(pointer.group(2), crate, seen)}'
        array = re.fullmatch(r'\[(.+);\s*(\w+)\]', kind)
        if array:
            length = array.group(2)
            if not length.isdigit():
                length = str(self.const_value(length, crate))
            return f'[{self.canonical(array.group(1), crate, seen)}; {length}]'
        function = function_type(kind)
        if function:
            parameters = [self.canonical(p, crate, seen) for p in function[0]]
            return f'fn({", ".join(parameters)}) -> {self.canonical(function[1], crate, seen)}'
        path = re.fullmatch(r'((?:\w+::)*)(\w+)', kind)
        if not path:
            return kind
        prefix = path.group(1).split('::')[0] if path.group(1) else None
        name = RUST_TYPES.get(path.group(2), path.group(2))
        owner = self.find(name, crate, prefix)
        if owner is None:
            return name
        item = owner.items[name]
        if item[0] == 'alias' and (owner.name, name) not in seen:
            return self.canonical(item[1], owner, seen + ((owner.name, name),))
        return f'{owner.name}::{name}'

    def mirror(self, name, crate):
        """The Rust (crate, item name) mirroring C typedef `name`."""
        for candidate in [crate] + [c for c in self.crates.values() if c is not crate]:
            if name in candidate.items:
                return candidate, name
            if name in candidate.mirrors:
                return candidate, candidate.mirrors[name]
        return None, None


# ---------------------------------------------------------------- comparison


def normalize(name):
    return name.replace('_', '').lower()


def strip_prefix(names):
    if len(names) < 2:
        return names
    split = [n.split('_') for n in names]
    common = 0
    while all(len(s) > common + 1 for s in split) and len({s[common] for s in split}) == 1:
        common += 1
    return ['_'.join(s[common:]) for s in split]


class Header:
    """One header's declarations, compared through the Rust workspace."""

    def __init__(self, path, crate, workspace, inferred):
        self.path, self.crate, self.workspace, self.inferred = path, crate, workspace, inferred
        self.declarations = parse_header(path)

    def mirror(self, name):
        """The Rust (crate, item) for C typedef `name`, through aliases."""
        owner, item = self.workspace.mirror(name, self.crate)
        if owner is None:
            owner, item = self.inferred.get(name, (None, None))
        if owner is None:
            return None, None
        resolved = self.workspace.canonical(item, owner)
        owner_name, _, item = resolved.partition('::')
        if owner_name in self.workspace.crates and item in self.workspace.crates[owner_name].items:
            return self.workspace.crates[owner_name], item
        return None, resolved

    def rust(self, kind):
        """A C type spelled in Rust, resolved through the Rust mirrors."""
        pointer = re.fullmatch(r'\*(const|mut) (.+)', kind)
        if pointer:
            return f'*{pointer.group(1)} {self.rust(pointer.group(2))}'
        array = re.fullmatch(r'\[(.+); (\w+)\]', kind)
        if array:
            length = array.group(2)
            if not length.isdigit() and length in self.declarations['constants']:
                length = str(self.declarations['constants'][length][0])
            return f'[{self.rust(array.group(1))}; {length}]'
        function = self.declarations['fns'][kind][0] if kind in self.declarations['fns'] else function_type(kind)
        if function:
            return f'fn({", ".join(self.rust(p) for p in function[0])}) -> {self.rust(function[1])}'
        owner, item = self.mirror(kind)
        if owner is not None:
            return f'{owner.name}::{item}'
        if item is not None:
            return item
        # An opaque handle without a Rust item crosses as void.
        return 'c_void' if kind in self.declarations['opaque'] else kind

    def same(self, c_kind, rust_kind, crate):
        """Whether the types agree; a C struct or enum without a mirror takes the Rust one."""
        expected, actual = self.rust(c_kind), self.workspace.canonical(rust_kind, crate)
        if expected == actual:
            return True
        while True:
            pointer = re.fullmatch(r'\*(const|mut) (.+)', c_kind)
            if not pointer or not actual.startswith(f'*{pointer.group(1)} '):
                break
            c_kind, actual = pointer.group(2), actual[len(pointer.group(1)) + 2:]
        if c_kind in self.declarations['enums'] and actual in INTEGERS:
            return True
        kind = 'struct' if c_kind in self.declarations['structs'] else 'enum'
        owner_name, _, item = actual.partition('::')
        owner = self.workspace.crates.get(owner_name)
        definition = owner.items.get(item) if owner else None
        if (c_kind in self.declarations['structs'] or c_kind in self.declarations['enums']) and \
                self.mirror(c_kind)[0] is None and definition and definition[0] == kind:
            self.inferred[c_kind] = (owner, item)
            return True
        return False


def import_header(path, crate, workspace, inferred):
    """The functions and function pointers of a C++ header in an `extern "C"` block."""
    text = strip_comments(path.read_text()).replace('std::', '')
    header = Header.__new__(Header)
    header.path, header.crate, header.workspace, header.inferred = path, crate, workspace, inferred
    header.declarations = {'structs': {}, 'opaque': {}, 'enums': {}, 'fns': {}, 'constants': {}, 'exports': {}}
    for match in re.finditer(r'\busing\s+(\w+)\s*=\s*([^;(]+?)\(\s*\*\s*\)\s*\(([^;]*?)\)\s*;', text):
        header.declarations['fns'][match.group(1)] = (
            (c_parameters(match.group(3)), c_type(match.group(2))), f'{path}:{line_of(text, match.start(1))}')
    for match in re.finditer(r'(?<=[;{}])\s*([\w\s*]+?[\s*])(\w+)\s*\(([^;()]*)\)\s*(?:noexcept\s*)?;', text):
        header.declarations['exports'][match.group(2)] = (
            (c_parameters(match.group(3)), c_type(match.group(1))), f'{path}:{line_of(text, match.start(2))}')
    return header


def compare_imports(root, workspace, inferred):
    """Compare the functions of IMPORTS with their Rust declarations."""
    errors = []
    for cpp, rust in IMPORTS.items():
        path, rust_path = root / cpp, root / rust
        crate = next(c for c in workspace.crates.values() if rust_path.is_relative_to(c.directory / 'src'))
        header = import_header(path, crate, workspace, inferred)
        text, declared = strip_comments(rust_path.read_text()), {}
        for block in re.finditer(r'\bunsafe\s+extern\s+"C"\s*\{', text):
            end = matching(text, block.end() - 1, '{', '}')
            for match in re.finditer(r'\bfn\s+(\w+)\s*\(', text[block.end():end]):
                start = block.end() + match.end() - 1
                close = matching(text, start, '(', ')')
                returns = re.match(r'\s*(?:->\s*([^;]+?)\s*)?;', text[close:])
                declared[match.group(1)] = (
                    (rust_parameters(text[start + 1:close - 1]), returns.group(1) or '()'),
                    f'{rust_path}:{line_of(text, start)}')
        exports = header.declarations['exports']
        for name in sorted(set(exports) - set(declared)):
            errors.append(f'{exports[name][1]}: {name} is not declared in {rust_path}')
        for name in sorted(set(declared) - set(exports)):
            errors.append(f'{declared[name][1]}: {name} is not declared in {path}')
        for name in sorted(set(exports) & set(declared)):
            (c_kinds, c_returns), location = exports[name]
            (rust_kinds, rust_returns), rust_location = declared[name]
            expected = [header.rust(kind) for kind in c_kinds + [c_returns]]
            actual = [workspace.canonical(kind, crate) for kind in rust_kinds + [rust_returns]]
            if expected != actual:
                errors.append(f'{location}: {name} has types {expected} in C++ but {actual} at {rust_location}')
        for name, (_, location) in header.declarations['fns'].items():
            owner, item = workspace.mirror(name, crate)
            if owner is None or owner.items[item][0] != 'alias':
                errors.append(f'{location}: no Rust `type {name}` mirrors the function pointer')
                continue
            expected, actual = header.rust(name), workspace.canonical(owner.items[item][1], owner)
            if expected != actual:
                errors.append(f'{location}: {name} is {expected} in C++ but {actual} at {owner.items[item][2]}')
    return errors


def check(root):
    workspace = Workspace(root)
    inferred = {}
    for _ in range(4):
        before = dict(inferred)
        errors = compare(root, workspace, inferred)
        if inferred == before:
            break
    return errors + compare_imports(root, workspace, inferred)


def compare(root, workspace, inferred):
    errors, used = [], set()
    c_exports = {}

    headers = (p for p in root.glob('src/**/include/gufo/*.h')
               if not p.relative_to(root).as_posix().startswith(('src/models/', 'src/families/')))
    for path in sorted(headers):
        crate = next((c for c in workspace.crates.values() if c.directory == path.parents[2]), None)
        if crate is None:
            errors.append(f'{path}: no Rust crate in {path.parents[2]}')
            continue
        header = Header(path, crate, workspace, inferred)
        declarations = header.declarations

        def exempt(name, key_file=path.name):
            if (key_file, name) in EXEMPT:
                used.add((key_file, name))
                return True
            return False

        for name, (signature, location) in declarations['exports'].items():
            c_exports[name] = (signature, location, header)
        for name, (_, location) in declarations['fns'].items():
            if exempt(name):
                continue
            owner, item = workspace.mirror(name, crate)
            if owner is None or owner.items[item][0] != 'alias':
                errors.append(f'{location}: no Rust `type {name}` mirrors the function pointer')
                continue
            expected = header.rust(name)
            actual = workspace.canonical(owner.items[item][1], owner)
            if expected != actual:
                errors.append(f'{location}: {name} is {expected} in C but {actual} at {owner.items[item][2]}')
        for name, (fields, location) in declarations['structs'].items():
            if exempt(name):
                continue
            owner, item = header.mirror(name)
            definition = owner.items[item] if owner else None
            if not definition or definition[0] != 'struct' or definition[1][0] != 'C':
                errors.append(f'{location}: no #[repr(C)] Rust struct mirrors {name}')
                continue
            rust = rust_fields(definition[1][1])
            if [f[0] for f in fields] != [f[0] for f in rust]:
                errors.append(f'{location}: {name} fields {[f[0] for f in fields]} differ from '
                              f'{[f[0] for f in rust]} at {definition[2]}')
                continue
            for (field, c_kind), (_, rust_kind) in zip(fields, rust):
                if not header.same(c_kind, rust_kind, owner):
                    errors.append(f'{location}: {name}.{field} is {header.rust(c_kind)} in C but '
                                  f'{workspace.canonical(rust_kind, owner)} at {definition[2]}')
        for name, (entries, location) in declarations['enums'].items():
            if exempt(name):
                continue
            owner, item = header.mirror(name)
            definition = owner.items[item] if owner else None
            if definition and definition[0] == 'enum' and definition[1][0] not in ('C', 'i32', 'u32'):
                errors.append(f'{location}: {name} is a C int but #[repr({definition[1][0]})] at {definition[2]}')
                continue
            if not definition or definition[0] != 'enum':
                # Rust reads it as a raw integer; a const named after an
                # enumerator's tail (GUFO_CHAT_ROLE_USER -> ROLE_USER) holds it.
                for enumerator, value in entries:
                    parts = enumerator.split('_')
                    tails = ('_'.join(parts[k:]) for k in range(1, len(parts)))
                    tail = next((t for t in tails if t in crate.consts), None)
                    if tail is None or exempt(enumerator):
                        continue
                    actual = workspace.const_value(crate.consts[tail][0], crate)
                    if actual != value:
                        errors.append(f'{location}: {enumerator} is {value} in C but {tail} is {actual} '
                                      f'at {crate.consts[tail][1]}')
                continue
            expected = list(zip(map(normalize, strip_prefix([e[0] for e in entries])), [e[1] for e in entries]))
            variants = rust_variants(definition[1][1], lambda e, o=owner: workspace.const_value(e, o))
            actual = [(normalize(v), value) for v, value in variants]
            if expected != actual:
                errors.append(f'{location}: {name} values {expected} differ from {actual} at {definition[2]}')
        for name, (value, location) in declarations['constants'].items():
            if name in crate.consts and not exempt(name):
                actual = workspace.const_value(crate.consts[name][0], crate)
                if actual != value:
                    errors.append(f'{location}: {name} is {value} in C but {actual} at {crate.consts[name][1]}')

    rust_exports = {}
    for crate in workspace.crates.values():
        for name, entry in crate.exports.items():
            rust_exports[name] = entry + (crate,)
    for name in sorted(set(c_exports) - set(rust_exports)):
        errors.append(f'{c_exports[name][1]}: {name} is declared but no Rust crate exports it')
    for name in sorted(set(rust_exports) - set(c_exports)):
        errors.append(f'{rust_exports[name][1]}: {name} is exported but no header declares it')
    for name in sorted(set(c_exports) & set(rust_exports)):
        (c_parameters_, c_returns), location, header = c_exports[name]
        (rust_parameters_, rust_returns), rust_location, crate = rust_exports[name]
        c_types, rust_types = c_parameters_ + [c_returns], rust_parameters_ + [rust_returns]
        if len(c_types) != len(rust_types) or not all(
                header.same(c, r, crate) for c, r in zip(c_types, rust_types)):
            expected = [header.rust(p) for p in c_types]
            actual = [workspace.canonical(p, crate) for p in rust_types]
            errors.append(f'{location}: {name} has types {expected} in C but {actual} at {rust_location}')
    for key in sorted(set(EXEMPT) - used):
        errors.append(f'stale exemption {key}: {EXEMPT[key]}')
    return errors


if __name__ == '__main__':
    errors = check(ROOT)
    if errors:
        raise SystemExit('\n'.join(errors))
    print('PASS: C headers match their Rust repr(C) mirrors and exported functions')
