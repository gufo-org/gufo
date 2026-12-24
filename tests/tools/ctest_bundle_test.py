#!/usr/bin/env python3
"""Bundled GPU tests keep their CTest selection, properties, fixtures and verdicts."""

import importlib.util
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'tools/ci'))
SPEC = importlib.util.spec_from_file_location(
    'ctest_bundle', ROOT / 'tools/ci/ctest_bundle.py')
bundle = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(bundle)


def prop(name, value):
    return {'name': name, 'value': value}


class CollectTest(unittest.TestCase):
    def tree(self, root):
        source, build = root / 'source', root / 'source/build'
        (source / 'src/models/ds41/tests/fixtures').mkdir(parents=True)
        (source / 'src/models/ds41/tests/fixtures/official.json').write_text('{}')
        (source / 'tests/fixtures').mkdir(parents=True)
        (source / 'tests/fixtures/goldens.json').write_text('[]')
        (source / 'tests/fixtures/unrelated.json').write_text('[]')
        (build / 'src/models/ds41/tests').mkdir(parents=True)
        for name in ('ds41_quality_test', 'ds41_cli_test'):
            (build / 'src/models/ds41/tests' / name).write_bytes(b'ELF ' + name.encode())
        (build / 'compile_commands.json').write_text(json.dumps([
            {'output': 'src/models/ds41/tests/CMakeFiles/ds41_quality_test.dir/quality_test.cpp.o',
             'command': f'g++ -DGUFO_DS41_OFFICIAL_FIXTURE=\\"{source}/src/models/ds41/tests/fixtures/official.json\\" '
                        f'-DGUFO_CHAT_TEMPLATE_HF_GOLDENS=\\"{source}/tests/fixtures/goldens.json\\" -c x.cpp'},
            {'output': 'tests/other/CMakeFiles/other_test.dir/other.cpp.o',
             'command': f'g++ -DOTHER=\\"{source}/tests/fixtures/unrelated.json\\" -c y.cpp'}]))
        executable = str(build / 'src/models/ds41/tests')
        (build / 'src/models/ds41/tests/CTestTestfile.cmake').write_text(
            f'add_test([=[ds41.chat]=] "{executable}/ds41_cli_test" "--sampled-chat")\n'
            f'set_tests_properties([=[ds41.chat]=] PROPERTIES LABELS "ds41")\n')
        tests = [
            {'name': 'ds41.target', 'command': [executable + '/ds41_quality_test'],
             'properties': [prop('LABELS', ['gpu', 'ds41']), prop('SKIP_RETURN_CODE', 77),
                            prop('RESOURCE_LOCK', ['ds41_model']), prop('WORKING_DIRECTORY', executable)]},
            {'name': 'ds41.dspark', 'command': [executable + '/ds41_quality_test', '--dspark'],
             'properties': [prop('LABELS', ['gpu', 'ds41']), prop('TIMEOUT', 1800.0)]},
            # CTest omits the command while the executable is not built yet.
            {'name': 'ds41.chat', 'properties': [prop('LABELS', ['ds41'])]},
            # Repository checks run an interpreter from the source tree; CPU CI keeps them.
            {'name': 'ds41.dataset', 'command': ['/nix/store/python3/bin/python3', str(source / 'dataset_test.py')],
             'properties': [prop('LABELS', ['cpu', 'ds41'])]}]
        return source, build, tests

    def test_collects_built_executables_properties_and_their_fixtures_only(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, build, tests = self.tree(root)
            with patch.object(bundle.subprocess, 'check_output', return_value=json.dumps({'tests': tests})) as ctest:
                manifest = bundle.collect(build, source, ['ds41'], root / 'out')
            self.assertIn('^(ds41)$', ctest.call_args.args[0])
            self.assertEqual([test['name'] for test in manifest['tests']], ['ds41.target', 'ds41.dspark', 'ds41.chat'])
            target, dspark, chat = manifest['tests']
            self.assertEqual((target['skip_return_code'], target['timeout_s']), (77, bundle.DEFAULT_TIMEOUT_S))
            self.assertEqual((dspark['args'], dspark['timeout_s']), (['--dspark'], 1800.0))
            self.assertEqual((chat['executable'], chat['args']), ('libexec/gufo-tests/ds41_cli_test', ['--sampled-chat']))
            self.assertEqual(sorted(manifest['fixtures']),
                             ['src/models/ds41/tests/fixtures/official.json', 'tests/fixtures/goldens.json'])
            self.assertTrue((root / 'out/share/gufo/ctest/source/tests/fixtures/goldens.json').is_file())
            self.assertFalse((root / 'out/share/gufo/ctest/source/tests/fixtures/unrelated.json').exists())
            self.assertEqual(sorted(path.name for path in (root / 'out/libexec/gufo-tests').iterdir()),
                             ['ds41_cli_test', 'ds41_quality_test'])
            self.assertEqual(json.loads((root / 'out' / bundle.MANIFEST).read_text())['source_dir'], str(source))

    def test_unsupported_properties_are_refused(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, build, tests = self.tree(root)
            tests[0]['properties'].append(prop('WILL_FAIL', True))
            with patch.object(bundle.subprocess, 'check_output', return_value=json.dumps({'tests': tests})):
                with self.assertRaisesRegex(ValueError, 'ds41.target: unsupported CTest properties WILL_FAIL'):
                    bundle.collect(build, source, ['ds41'], root / 'out')


@unittest.skipUnless(shutil.which('ctest'), 'needs ctest')
class DoctestSuiteTest(unittest.TestCase):
    """CTest itself reads suites registered by cmake/GufoDiscoverTests.cmake."""

    def select(self, build, script):
        values = {'PREFIX': 'suite_test', 'LABELS': 'ds41', 'EXECUTABLE': build / 'suite_test',
                  'DIRECTORY': build, 'LIST': build / 'suite_test_cases.cmake'}
        include = build / 'suite_test_cases_include.cmake'
        include.write_text(''.join(f'set(GUFO_DISCOVER_{key} [==[{value}]==])\n' for key, value in values.items())
                           + f'include([==[{ROOT}/cmake/GufoDiscoverTests.cmake]==])\n')
        (build / 'CTestTestfile.cmake').write_text(f'include("{include}")\n')
        if script:
            values['EXECUTABLE'].write_text('#!/bin/sh\n' + script)
            values['EXECUTABLE'].chmod(0o755)
        return [(test['name'], executable.name) for test, executable in bundle.selected(build, ['ds41'])]

    def test_a_suite_is_selected_before_and_after_its_build(self):
        with tempfile.TemporaryDirectory() as directory:
            build = Path(directory).resolve()
            self.assertEqual(self.select(build, None), [('suite_test.NOT_BUILT', 'suite_test')])
            self.assertEqual(self.select(build, 'echo one; echo two\n'),
                             [('suite_test.one', 'suite_test'), ('suite_test.two', 'suite_test')])

    def test_a_suite_whose_cases_cannot_be_listed_is_an_error(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, 'suite_test.DISCOVERY_FAILED: CTest has no command'):
                self.select(Path(directory).resolve(), 'exit 3\n')


class PresetTest(unittest.TestCase):
    def test_a_filter_that_selects_nothing_fails(self):
        presets = {row['name']: row for row in json.loads((ROOT / 'CMakePresets.json').read_text())['testPresets']}
        for name, preset in presets.items():
            while 'execution' not in preset and 'inherits' in preset:
                preset = presets[preset['inherits']]
            self.assertEqual(preset.get('execution', {}).get('noTestsAction'), 'error', name)


class RunTest(unittest.TestCase):
    def bundle(self, root, script):
        (root / 'tests').mkdir(parents=True)
        launcher = root / 'tests/fake_test'
        launcher.write_text('#!/bin/sh\n' + script)
        launcher.chmod(0o755)
        (root / bundle.SOURCE).mkdir(parents=True)
        tests = [{'name': name, 'executable': 'libexec/gufo-tests/fake_test', 'args': [name],
                  'labels': labels, 'timeout_s': 5, 'skip_return_code': 77, 'environment': {'FROM_CTEST': '1'}}
                 for name, labels in (('ds41.pass', ['ds41']), ('ds41.skip', ['ds41']), ('ds41.fail', ['ds41', 'gpu']),
                                      ('other.fail', ['other']))]
        (root / bundle.MANIFEST).write_text(json.dumps({'schema': 1, 'tests': tests}))

    def test_verdicts_follow_ctest_and_the_environment_reaches_the_test(self):
        script = ('test "$FROM_CTEST$MODEL" = 1/weights || exit 3\n'
                  'test -d "$GUFO_TEST_SOURCE_DIR" || exit 4\n'
                  'case "$1" in ds41.pass) exit 0;; ds41.skip) exit 77;; *) echo broken; exit 1;; esac\n')
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.bundle(root / 'bundle', script)
            results = bundle.run(root / 'bundle', ['ds41'], {'MODEL': '/weights'}, root / 'out')
            saved = json.loads((root / 'out/results.json').read_text())
        self.assertEqual(results['status'], 'failed')
        self.assertEqual(saved, results)
        self.assertEqual([(row['name'], row['status']) for row in results['tests']],
                         [('ds41.pass', 'passed'), ('ds41.skip', 'skipped'), ('ds41.fail', 'failed')])
        self.assertIn('broken', results['tests'][2]['log_tail'])

    def test_timeouts_fail(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.bundle(root / 'bundle', 'exec sleep 30\n')
            manifest = json.loads((root / 'bundle' / bundle.MANIFEST).read_text())
            manifest['tests'] = manifest['tests'][:1]
            manifest['tests'][0]['timeout_s'] = 0.5
            (root / 'bundle' / bundle.MANIFEST).write_text(json.dumps(manifest))
            results = bundle.run(root / 'bundle', ['ds41'], {}, root / 'out')
        self.assertEqual(results['tests'][0]['status'], 'failed')
        self.assertIn('timed out', results['tests'][0]['error'])

    def test_a_label_without_tests_is_an_error(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.bundle(root / 'bundle', 'exit 0\n')
            with self.assertRaisesRegex(ValueError, 'no tests labelled qwen27b'):
                bundle.run(root / 'bundle', ['qwen27b'], {}, root / 'out')


if __name__ == '__main__':
    unittest.main()
