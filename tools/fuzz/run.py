#!/usr/bin/env python3
"""Build and run the fuzz targets; see docs/internal/fuzzing.md.

  run.py build                      build every target
  run.py run [target...]            fuzz each target in turn
  run.py minimize [target...]       drop corpus files that add no coverage
  run.py replay target input...     run single inputs with the sanitizers
  run.py plain target input...      run single inputs as a release build does
"""

import argparse
import concurrent.futures
import os
import pathlib
import re
import shutil
import subprocess
import sys
import time
import tomllib

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(HERE))
import seeds  # noqa: E402

TRIPLE = 'x86_64-unknown-linux-gnu'
# Seconds and MiB one input may take, before it counts as a finding.
TIMEOUT = 10
MEMORY = 2048
MAX_LEN = 65536


def targets():
    manifest = tomllib.loads((HERE / 'Cargo.toml').read_text())
    return [binary['name'] for binary in manifest['bin']]


def environment():
    env = dict(os.environ)
    # The pinned stable toolchain has the ASan runtime but accepts
    # -Zsanitizer only with this; no other build sets it.
    env['RUSTC_BOOTSTRAP'] = '1'
    # Not a default: `nix develop` sets both to GCC, which has no libFuzzer.
    env['CC'] = 'clang'
    env['CXX'] = 'clang++'
    env['ASAN_OPTIONS'] = 'allocator_may_return_null=1:detect_stack_use_after_return=0'
    return env


def build():
    subprocess.run(['cargo', 'fuzz', 'build', '--fuzz-dir', str(HERE)],
                   cwd=ROOT, env=environment(), check=True)


def plain(target, inputs):
    """Runs inputs in the release configuration on a server-sized stack."""
    env = {name: value for name, value in os.environ.items() if name not in ('CC', 'CXX')}
    env['GUFO_FUZZ_VERBOSE'] = '1'
    subprocess.run(['cargo', 'build', '--release', '--example', 'plain', '--target-dir',
                    str(HERE / 'target/plain')], cwd=HERE, env=env, check=True)
    command = [str(HERE / 'target/plain/release/examples/plain'), target]
    # One process each: a stack overflow ends the process.
    codes = [subprocess.run([*command, path], env=env).returncode for path in inputs]
    for path, code in zip(inputs, codes, strict=True):
        if code:
            print(f'status {code}: {path}')
    return int(any(codes))


def binary(target):
    return HERE / 'target' / TRIPLE / 'release' / target


def limits(args):
    return [f'-timeout={args.timeout}', f'-rss_limit_mb={args.memory}',
            f'-max_len={args.max_len}']


def signature(log):
    """The kind of a finding and its first frames in Gufo code."""
    text = log.read_text(errors='replace')
    kind = re.search(r'ERROR: (?:AddressSanitizer|libFuzzer|LeakSanitizer): ([\w-]+)', text)
    panic = re.search(r'panicked at (?:\S*/)?((?:[^/\s]+/){2}[^/\s]+:\d+)', text)
    frames = re.findall(rf'#\d+ 0x[0-9a-f]+ in .*? {ROOT}/(src/[\w./-]+:\d+)', text)
    return ' '.join([kind[1] if kind else 'unknown',
                     *([panic[1]] if panic else []), *list(dict.fromkeys(frames))[:3]])


def worker(target, args, index, deadline):
    """Fuzzes until `deadline`, starting again after each finding."""
    work = args.work / target
    found = {}
    for attempt in range(args.findings):
        left = int(deadline - time.monotonic())
        if left <= 0:
            break
        log = work / 'logs' / f'{index}-{attempt}.log'
        prefix = work / 'findings' / f'{int(time.time())}-{index}-{attempt}-'
        command = [str(binary(target)), str(work / 'corpus'), '-reload=1',
                   f'-artifact_prefix={prefix}', f'-max_total_time={left}',
                   *limits(args)]
        with log.open('wb') as output:
            status = subprocess.run(command, env=environment(), stdout=output,
                                    stderr=subprocess.STDOUT, cwd=work).returncode
        if status == 0:
            break
        found.setdefault(signature(log), sorted(prefix.parent.glob(prefix.name + '*')))
    return found


def fuzz(target, args):
    work = args.work / target
    shutil.rmtree(work / 'logs', ignore_errors=True)
    for name in ('corpus', 'findings', 'logs'):
        (work / name).mkdir(parents=True, exist_ok=True)
    for name, data in seeds.of(target, ROOT):
        (work / 'corpus' / f'seed-{name}').write_bytes(data)
    deadline = time.monotonic() + args.seconds
    with concurrent.futures.ThreadPoolExecutor(args.jobs) as pool:
        results = list(pool.map(lambda index: worker(target, args, index, deadline),
                                range(args.jobs)))
    found = {}
    for result in results:
        for name, paths in result.items():
            found.setdefault(name, paths)
    executed = [re.findall(r'^#(\d+)', log.read_text(errors='replace'), re.M)
                for log in (work / 'logs').glob('*.log')]
    runs = sum(int(counts[-1]) for counts in executed if counts)
    print(f'{target}: {args.seconds} s, {runs} runs, '
          f'{len(list((work / "corpus").iterdir()))} corpus files, '
          f'{len(found)} distinct findings', flush=True)
    for name, paths in found.items():
        print(f'  {name}: {", ".join(map(str, paths))}', flush=True)
    return not found


def minimize(target, args):
    corpus = args.work / target / 'corpus'
    kept = corpus.with_name('minimized')
    shutil.rmtree(kept, ignore_errors=True)
    kept.mkdir(parents=True)
    before = len(list(corpus.iterdir()))
    subprocess.run([str(binary(target)), '-merge=1', *limits(args), str(kept), str(corpus)],
                   env=environment(), stderr=subprocess.DEVNULL, check=True)
    shutil.rmtree(corpus)
    kept.rename(corpus)
    print(f'{target}: {before} corpus files, now {len(list(corpus.iterdir()))}', flush=True)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('command', choices=['build', 'run', 'minimize', 'replay', 'plain'])
    parser.add_argument('names', nargs='*')
    parser.add_argument('--seconds', type=int, default=300, help='per target')
    parser.add_argument('--jobs', type=int, default=8)
    parser.add_argument('--findings', type=int, default=20,
                        help='restarts of one worker after a finding')
    parser.add_argument('--timeout', type=int, default=TIMEOUT)
    parser.add_argument('--memory', type=int, default=MEMORY, help='MiB')
    parser.add_argument('--max-len', type=int, default=MAX_LEN)
    parser.add_argument('--work', type=pathlib.Path, default=HERE / 'work',
                        help='corpus, findings and logs')
    args = parser.parse_intermixed_args()
    args.work = args.work.resolve()
    if args.command == 'build':
        build()
        return 0
    if args.command == 'replay':
        target, *inputs = args.names
        return subprocess.run([str(binary(target)), *limits(args), *inputs],
                              env=environment()).returncode
    if args.command == 'plain':
        return plain(args.names[0], args.names[1:])
    unknown = set(args.names) - set(targets())
    if unknown:
        parser.error(f'unknown targets: {", ".join(sorted(unknown))}')
    if args.command == 'minimize':
        for target in args.names or targets():
            minimize(target, args)
        return 0
    clean = [fuzz(target, args) for target in args.names or targets()]
    return 0 if all(clean) else 1


if __name__ == '__main__':
    raise SystemExit(main())
