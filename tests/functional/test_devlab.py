"""Hosted CPU contracts for Devlab ownership, pinned assets, speed evidence and reports."""

import hashlib
import json
import re
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
import unittest.mock
from unittest.mock import patch

import cache_rotation
import cluster
import devlab_models
import devlab_plan
import devlab_run
import report
import phases
import run as run_module
import service_phases

NPU_MODELS = {'embedding-gemma2-npu', 'qwen3-asr-npu', 'qwen3-tts-custom-npu'}


def without_npu(data):
    """The registry without its NPU variants, for checks of generic behavior."""
    data = {**data, 'models': {key: model for key, model in data['models'].items() if not model.get('npu')}}
    data['rules'] = [{**rule, 'owners': [owner for owner in rule['owners'] if owner not in NPU_MODELS]}
                     for rule in data['rules']]
    return data


def suites_only(data):
    """The registry without NPU variants or GPU tests, for checks of how suites shard and run."""
    data = without_npu(data)
    return {**data, 'models': {key: {field: value for field, value in model.items() if field != 'ctest'}
                               for key, model in data['models'].items()}}


class PlanTest(unittest.TestCase):
    def setUp(self):
        # Ownership contracts hold for every model, disabled ones included.
        self.registry = devlab_models.registry()
        self.data = {**self.registry, 'disabled': {}}

    def plan(self, *paths, **kwargs):
        return devlab_plan.select(paths, self.data, **kwargs)

    def test_disabled_models_are_named_and_not_planned(self):
        data = {**self.registry, 'disabled': {'deepseek41': 'reason'}}
        plan = devlab_plan.select(['src/models/deepseek41flash/model.cpp', 'src/runtime/sampling/sampling.cpp'], data)
        self.assertEqual({item['id'] for item in plan['models']},
                         {'flash-next-q4', 'qwen27-q4', 'inkling-2-mini', 'nemochonk-nano', 'qwen4-35b-a3b-q4'})
        self.assertNotIn('deepseek41', {group['profile'].split('/')[0] for group in plan['groups']})
        self.assertEqual([row['id'] for row in plan['disabled']], ['deepseek41'])
        self.assertTrue(plan['disabled'][0]['reason'])
        self.assertEqual(devlab_models.asset_keys(plan, data),
                         ['dflash2', 'flash-next', 'flash-next-dflash2', 'inkling2', 'inkling2-dflash2', 'nemochonk-nano', 'qwen27',
                          'qwen4-35b-a3b', 'qwen4-35b-a3b-dflash2'])
        broken = {**self.registry, 'disabled': {'deepseek-typo': 'reason'}}
        with patch('devlab_models.json.loads', return_value=broken):
            with self.assertRaises(ValueError):
                devlab_models.registry()

    def test_curated_suites_apply_at_every_tier(self):
        suites = set(self.registry['models']['qwen27-q4']['suites'])
        for tier in ('pr', 'full'):
            with self.subTest(tier=tier):
                plan = self.plan('src/models/qwen/engine.cpp', tier=tier)
                planned = [suite for group in plan['groups'] for suite in group['suites']]
                self.assertEqual(sorted(planned), sorted(suites))
                self.assertFalse(plan['release_only'] or plan['deferred'])
                self.assertIn('tool-reasoning', {row['suite'] for row in plan['out_of_scope']})
        unknown = {**self.data, 'models': {**self.data['models'], 'qwen27-q4': {
            **self.data['models']['qwen27-q4'], 'suites': ['cache', 'no-such-suite']}}}
        with self.assertRaises(ValueError):
            devlab_plan.select(['src/models/qwen/engine.cpp'], unknown)

    def test_deepseek_runs_its_own_paths_and_leaves_shared_ones_to_flash_next(self):
        # DeepSeek runs the suites its runtime, cache, DSpark, template and native
        # tool syntax change; Flash-Next covers the server-generic suites.
        def suites(path, model):
            return {suite for group in self.plan(path)['groups']
                    if group['profile'].startswith(model + '/') for suite in group['suites']}
        deepseek = suites('src/models/deepseek41flash/engine.cpp', 'deepseek41')
        flash = suites('src/models/qwen38_flash_next/engine.cpp', 'flash-next-q4')
        self.assertTrue({'cache', 'cache-bridge', 'cache-depth', 'cache-edits', 'batch',
                         'prefill-scheduling', 'tools', 'tool-native-schemas', 'tool-streaming',
                         'structured', 'sampling-defaults', 'reasoning-budget'} <= deepseek)
        # Left to Flash-Next and Qwen27 so DeepSeek fits two devices.
        shared = {'sampling-ranges', 'stream-start', 'progress', 'metrics', 'tool-edges', 'tool-mixed',
                  'cache-concurrency', 'cache-shared-prefix', 'cache-rotation',
                  'tool-reasoning', 'cache-growth'}
        self.assertFalse(shared & deepseek)
        self.assertLessEqual(shared, flash)
        self.assertLessEqual(deepseek, flash)

    def test_model_settings_override_its_configurations(self):
        # DeepSeek checkpoints are too small for the shared 2 GiB bridge budget.
        groups = {(group['profile'], group['configuration']): group['settings']
                  for group in self.plan('src/runtime/sampling/sampling.cpp',
                                         'src/models/deepseek41flash/engine.cpp')['groups']}
        self.assertEqual(groups[('deepseek41/dspark', 'cache-pressure')]['cache_ram_bytes'], 240 << 20)
        self.assertEqual(groups[('flash-next-q4/dflash2', 'cache-pressure')]['cache_ram_bytes'], 2 << 30)
        self.assertNotIn('cache_ram_bytes', groups[('deepseek41/dspark', 'standard')])
        unknown = {**self.data, 'models': {**self.data['models'], 'deepseek41': {
            **self.data['models']['deepseek41'], 'settings': {'no-such-configuration': {}}}}}
        with self.assertRaises(ValueError):
            devlab_plan.select(['src/models/deepseek41flash/engine.cpp'], unknown)

    def models(self, *paths, **kwargs):
        return {item['id'] for item in self.plan(*paths, **kwargs)['models']}

    def test_loom_runs_its_smoke_check(self):
        plan = self.plan('src/models/loom/loom_runner.cpp')
        self.assertEqual({item['id'] for item in plan['models']}, {'loom-qwen3.5-2b'})
        self.assertEqual([(group['profile'], group['suites']) for group in plan['groups']],
                         [('loom-qwen3.5-2b/native', ['loom-smoke'])])
        self.assertEqual(devlab_models.asset_keys(plan, self.registry),
                         ['loom-qwen35-2b', 'loom-qwen35-2b-gguf'])

    def test_music_runs_its_service_with_the_decoder(self):
        for path in ('src/models/yue2/provider.cpp', 'src/serving/media/media_service/src/jobs.rs',
                     'src/ext/audio_generation.hpp'):
            with self.subTest(path=path):
                self.assertEqual(self.models(path), {'yue2-3b'})
        plan = self.plan('src/models/yue2/hip/kernels.hip')
        self.assertEqual([(group['profile'], group['suites']) for group in plan['groups']],
                         [('yue2-3b/native', ['music-http'])])
        self.assertIn('*.semantic_ms', plan['models'][0]['timing_checks'])
        self.assertEqual(devlab_models.asset_keys(plan, self.registry), ['yue2', 'yue2-vae'])
        assets = {'yue2': '/weights/yue2', 'yue2-vae': '/weights/vae'}
        with patch.object(devlab_models, 'registry', return_value=self.registry), \
                patch.object(devlab_run, 'registry', return_value=self.registry):
            command = devlab_models.service_command('yue2-3b', Path('/gufo'), assets, Path('/audio'), 'phases')
            args = devlab_run.service_args('yue2-3b', Path('/gufo'), Path('/main'), assets, Path('/out'))
        self.assertEqual(command[1:3], ['serve', 'audio-generation'])
        self.assertEqual(command[command.index('--vae-model') + 1], '/weights/vae')
        self.assertEqual(args[2:3], ['music'])
        self.assertEqual(args[args.index('--vae-model') + 1], '/weights/vae')

    def test_shared_llm_covers_every_llm(self):
        for path in ('src/runtime/sampling/sampling.cpp', 'src/runtime/cache/cache.cpp',
                     'src/serving/text/text_model_runner.cpp'):
            with self.subTest(path=path):
                self.assertEqual(self.models(path), {'flash-next-q4', 'qwen27-q4', 'inkling-2-mini', 'nemochonk-nano', 'qwen4-35b-a3b-q4'})

    def test_shared_qwen_covers_its_consumers(self):
        # DeepSeek has its own tokenizer and template, and no shared-Qwen profile.
        # Qwen-Image and the reranker take the tokenizer, Qwen3-TTS the control
        # tokens; speech and music link the kernels, and no LLM the eager layer.
        text = {'flash-next-q4', 'qwen4-35b-a3b-q4', 'qwen27-q4'}
        tts = {'qwen3-tts-base', 'qwen3-tts-custom', 'qwen3-tts-design', 'qwen3-tts-custom-npu'}
        for path, expected in [('src/families/qwen/text/chat_template.hpp', text),
                               ('src/families/qwen/vision/encoder.hip', text),
                               ('src/families/qwen/draft_vocab/draft_vocab.hpp', text),
                               ('src/families/qwen/config/qwen_config.cpp', text),
                               ('src/families/qwen/new_library/file.cpp', text),
                               ('src/families/qwen/kernels/gemv.hip', text | tts | {'yue2-3b'}),
                               ('src/families/qwen/hip_common/rope.hpp', text | tts | {'yue2-3b'}),
                               ('src/families/qwen/eager/eager_ops.hip', tts | {'qwen-image-turbo', 'yue2-3b'}),
                               ('src/families/qwen/text/tokenizer.cpp',
                                text | tts | {'qwen-image-turbo', 'qwen3-reranker-0.6b'}),
                               ('src/families/qwen/control_tokens/control_tokens.hpp',
                                text | tts | {'qwen-image-turbo', 'qwen3-reranker-0.6b'})]:
            with self.subTest(path=path):
                self.assertEqual(self.models(path), expected)

    def test_every_selected_llm_has_correctness_suites(self):
        # A selected text model without a planned suite reports missing correctness.
        # Sample both registries' patterns, so a narrow suite rule under a broad
        # selection rule is planned too.
        manifest = json.loads((devlab_models.HERE / 'impact.json').read_text())
        patterns = {pattern for rules in (self.data['rules'], manifest['rules'])
                    for rule in rules for pattern in rule['paths']}
        for pattern in sorted(patterns):
            path = pattern.replace('**', 'x').replace('*', 'x')
            plan = self.plan(path)
            planned = {group['profile'].split('/')[0] for group in plan['groups']}
            for model in plan['models']:
                if model['category'] == 'llm' and not model.get('gpu_tests_only'):
                    with self.subTest(path=path, model=model['id']):
                        self.assertIn(model['id'], planned)

    def test_own_paths_on_pr_model_skips_shared_changes_until_full(self):
        # DeepSeek V4.1 streams a 280 GiB model: PRs run it for its own paths only.
        own = 'src/models/deepseek41flash/engine.cpp'
        shared = 'src/runtime/sampling/sampling.cpp'
        self.assertEqual(self.models(own), {'deepseek41'})
        self.assertNotIn('deepseek41', self.models(shared))
        self.assertIn('deepseek41', self.models(own, shared))
        self.assertIn('deepseek41', self.models(shared, tier='full'))

    def test_private_model_and_mixed_paths_preserve_both(self):
        private = 'src/models/deepseek41flash/model.cpp'
        self.assertEqual(self.models(private), {'deepseek41'})
        self.assertEqual(self.models(private, 'src/runtime/sampling/sampling.cpp'), {'flash-next-q4', 'qwen27-q4', 'inkling-2-mini', 'nemochonk-nano', 'qwen4-35b-a3b-q4'} | {'deepseek41'})
        self.assertEqual(self.models('src/models/qwen/hip/attention.hip'), {'qwen27-q4'})
        self.assertEqual(self.models('src/models/qwen38_flash_next/engine.cpp'), {'flash-next-q4'})

    def test_global_changes_cover_every_model_but_one_image_representative(self):
        self.assertEqual(self.models('src/serving/program/model/cpp/serve_request.cpp'),
                         {'flash-next-q4', 'qwen27-q4', 'inkling-2-mini', 'nemochonk-nano', 'qwen4-35b-a3b-q4'} | {'qwen3-tts-base', 'qwen3-tts-custom', 'qwen3-tts-design', 'qwen3-tts-custom-npu'} | NPU_MODELS |
                         {'embedding-gemma2', 'qwen3-asr', 'qwen-image-turbo'})
        self.assertIn('qwen-image', self.models('src/serving/program/model/cpp/serve_request.cpp', tier='full'))
        self.assertEqual(self.models('new-unclassified-file'), self.models('CMakeLists.txt'))

    def test_hosted_check_list_selects_no_model(self):
        # Hosted CPU test sources, which CI runs itself, select no model.
        self.assertEqual(self.models('tests/cli/dispatch/text/bench_test.cpp'), set())
        self.assertEqual(self.models('tests/cli/dispatch/text/bench_test.cpp', 'src/models/embedding_gemma2/hip/ops.hip'),
                         {'embedding-gemma2', 'embedding-gemma2-npu'})
        self.assertEqual(self.models('cmake/toolchains/windows-therock.cmake'), self.models('CMakeLists.txt'))
        # Other hosted test sources select none either; the code they test still does.
        self.assertEqual(self.models('tests/serving/api/openai_chat_test.cpp', 'tests/serving/api/http_server_test.cpp'), set())
        for path in ('src/serving/api/router/src/chat.rs', 'src/serving/api/router/src/completions.rs',
                     'src/serving/api/router/src/generation.rs', 'src/serving/api/router/src/logprobs.rs',
                     'src/serving/text/backend/src/scheduled.rs'):
            with self.subTest(path=path):
                self.assertEqual(self.models('tests/serving/api/openai_chat_test.cpp', path),
                                 {'flash-next-q4', 'qwen27-q4', 'inkling-2-mini', 'nemochonk-nano', 'qwen4-35b-a3b-q4'})
        for path in ('tests/serving/audio/audio_websocket_test.cpp', 'src/serving/api/router/src/socket.rs',
                     'src/serving/audio/src/transcription_socket.rs', 'src/serving/audio/src/voice_socket.rs'):
            with self.subTest(path=path):
                self.assertEqual(self.models(path),
                                 {'qwen3-asr', 'qwen3-asr-npu'} | {'qwen3-tts-base', 'qwen3-tts-custom', 'qwen3-tts-design', 'qwen3-tts-custom-npu'})
        self.assertEqual(self.models('tests/cli/unlisted_test.cpp'), set())
        for path in ('tools/bench/model-bench.py', 'schemas/benchmarks.schema.json', 'vcpkg.json',
                     'examples/extension_template/extension.json', 'include/gufo/ext/tts.hpp',
                     'src/tooling/eval/src/lib.rs', 'src/serving/decision/cpp/decision_runner.cpp',
                     'src/serving/vision/video_jobs/src/lib.rs', 'src/ext/video.hpp'):
            with self.subTest(path=path):
                self.assertEqual(self.models(path), set())

    def test_shared_api_and_build_paths_select_every_model_by_rule(self):
        # An explicit rule, not the fallback; Cargo and extension changes gate speed like a build change.
        for path in ('src/serving/api/api_host.cpp', 'src/serving/launch/serve_launch.cpp',
                     'src/serving/metrics/src/lib.rs', 'src/ext/runtime.cpp', 'include/gufo/ext/registry.hpp',
                     'Cargo.lock', 'rust-toolchain.toml', 'extensions.lock'):
            with self.subTest(path=path):
                plan = self.plan(path)
                self.assertEqual({model['id'] for model in plan['models']}, self.models('CMakeLists.txt'))
                self.assertEqual(plan['paths'][0]['rules'], ['shared-infrastructure'])
                self.assertTrue(all(model['timing_checks'] for model in plan['models']))

    def test_service_changes_select_no_llm(self):
        shims = 'src/cli/dispatch/'
        for path, category in [
            (shims + 'src/serve/image.rs', {'image'}),
            (shims + 'src/serve/speech.rs', {'asr', 'tts'}),
            ('src/serving/program/model/cpp/speak_host.cpp', {'tts'}),
            ('src/serving/program/model/cpp/decide_host.cpp', set()),
            (shims + 'src/serve/decision.rs', set()),
            (shims + 'src/serve/video.rs', set()),
            # Only the services' hosted tests include it, no GPU test.
            ('tests/support/serve_scenario.hpp', set()),
            # The hosted jobs and the plan job run the planner's own tests.
            ('tests/functional/test_devlab.py', set())]:
            with self.subTest(path=path):
                self.assertEqual({model['category'] for model in self.plan(path)['models']}, category)

    def test_launch_and_command_line_files_keep_every_llm(self):
        root = devlab_models.HERE.parents[1]
        llms = self.models('src/runtime/sampling/sampling.cpp')
        everything = self.models('CMakeLists.txt')
        # Files of one modality other than text, which no LLM command line or launch runs.
        shims = 'src/cli/dispatch/'
        host = 'src/serving/program/model/cpp/'
        other = {host + 'decide_host.cpp', host + 'speak_host.cpp',
                 host + 'transcribe_host.cpp', host + 'transcribe_host.hpp',
                 host + 'video_host.cpp', host + 'video_host.hpp',
                 *(f'{shims}src/serve/{name}.rs' for name in
                   ('decision', 'embedding', 'image', 'media', 'rerank', 'speech', 'video'))}
        # Sampling options run on Flash-Next alone (text-optional-features).
        narrowed = other | {shims + 'src/sampling.rs'}
        files = {path.relative_to(root).as_posix() for folder in ('src/serving/launch', host, shims)
                 for path in (root / folder).rglob('*') if path.is_file()}
        self.assertLessEqual(narrowed, files)
        for path in sorted(files - narrowed):
            with self.subTest(path=path):
                self.assertLessEqual(everything, self.models(path))
        for path in sorted(other):
            with self.subTest(path=path):
                self.assertFalse(llms & self.models(path))
        # Other code an LLM routes, builds or is tested through.
        for path in ('src/serving/api/api_host.cpp', 'src/formats/png/src/lib.rs', 'Cargo.toml', 'Cargo.lock',
                     'src/platform/ffi/rust_bundle/src/lib.rs', 'tests/functional/runner.py'):
            with self.subTest(path=path):
                self.assertLessEqual(llms, self.models(path))
        # The reranker launches through these files, and so does each service that moves to Rust.
        for path in ('src/serving/launch/serve_host/src/launch.rs', 'src/serving/launch/model_serve_launch.cpp',
                     shims + 'src/serve/model.rs'):
            with self.subTest(path=path):
                self.assertEqual(self.models(path), everything | {'qwen3-reranker-0.6b', 'yue2-3b'})

    def test_only_workflows_devlab_runs_select_models(self):
        """The Linux validation workflow and the build it calls; the rest cannot change what Devlab tests."""
        root = devlab_models.HERE.parents[1]
        if not (root / '.github').exists():
            self.skipTest('no .github in this source tree')
        everything = self.models('CMakeLists.txt')
        used, called = set(), {'.github/workflows/devlab-linux.yml'}
        while called:
            used |= called
            called = {path for file in called
                      for path in re.findall(r'uses: \./(\S+)', (root / file).read_text(encoding='utf-8'))} - used
            # Pruning runs after the build and only deletes caches.
            called.discard('.github/workflows/caches.yml')
        self.assertIn('.github/workflows/linux-build.yml', used)
        for file in sorted(path for path in (root / '.github').rglob('*') if path.is_file()):
            path = file.relative_to(root).as_posix()
            with self.subTest(path=path):
                self.assertEqual(self.models(path), everything if path in used else set())

    def test_public_headers_with_code_are_not_hosted_only(self):
        # "hosted-only" takes include/gufo/ext/ because its headers forward to src/.
        root = devlab_models.HERE.parents[1]
        forwarding = re.compile(r'\s*(//.*|#\s*(pragma once|include|if|ifdef|ifndef|else|endif)\b.*)?')
        for header in sorted((root / 'include/gufo/ext').rglob('*')):
            if header.suffix not in ('.hpp', '.h', '.def'):
                continue
            path = header.relative_to(root).as_posix()
            if not all(forwarding.fullmatch(line) for line in header.read_text(encoding='utf-8').splitlines()):
                with self.subTest(path=path):
                    self.assertNotIn('hosted-only', self.plan(path)['paths'][0]['rules'])

    def test_harness_modules_are_not_hosted_only(self):
        # Suites also import modules from tools/, which "hosted-only" takes otherwise.
        root = devlab_models.HERE.parents[1]
        for module in run_module.harness_files():
            path = module.relative_to(root).as_posix()
            with self.subTest(path=path):
                self.assertTrue(self.models(path) & self.models('src/runtime/sampling/sampling.cpp'))

    def test_category_and_fixture_ownership(self):
        for path, expected in [
            ('src/models/embedding_gemma2/hip/ops.hip', {'embedding-gemma2', 'embedding-gemma2-npu'}),
            ('src/serving/api/router/src/transcription.rs', {'qwen3-asr', 'qwen3-asr-npu'}),
            # The WebSocket protocols' Rust homes and the shared turn detector (#1507).
            ('src/protocol/realtime_voice/src/session.rs', {'qwen3-asr', 'qwen3-asr-npu'}),
            ('src/serving/audio/src/voice_activity.rs', {'qwen3-asr', 'qwen3-asr-npu'}),
            ('src/protocol/speech_stream/src/lib.rs',
             {'qwen3-tts-base', 'qwen3-tts-custom', 'qwen3-tts-design', 'qwen3-tts-custom-npu'}),
            ('src/models/qwen3_tts/hip/synthesis_runtime.cpp', {'qwen3-tts-base', 'qwen3-tts-custom', 'qwen3-tts-design', 'qwen3-tts-custom-npu'}),
            ('tests/functional/fixtures/audio/clear-english-voice.wav',
             {'qwen3-asr', 'qwen3-asr-npu'} | {'qwen3-tts-base', 'qwen3-tts-custom', 'qwen3-tts-design', 'qwen3-tts-custom-npu'}),
            ('src/platform/npu/bfp_gemm.cpp', NPU_MODELS),
            ('src/models/qwen_image_21/hip/denoise.hip', {'qwen-image-turbo'}),
            ('src/serving/api/router/src/painter.rs', {'qwen-image-turbo'}),
            ('src/serving/api/router/src/images.rs', {'qwen-image-turbo'})]:
            self.assertEqual(self.models(path), expected)
        self.assertEqual(self.models('docs/server.md'), set())
        self.assertEqual(self.models('src/models/minimax_h3/runtime.cpp'), set())

    def test_serving_and_contract_paths_select_their_category(self):
        llms = self.models('src/runtime/sampling/sampling.cpp')
        asr = {'qwen3-asr', 'qwen3-asr-npu'}
        tts = {'qwen3-tts-base', 'qwen3-tts-custom', 'qwen3-tts-design', 'qwen3-tts-custom-npu'}
        embedding = {'embedding-gemma2', 'embedding-gemma2-npu'}
        rerank = {'qwen3-reranker-0.6b'}
        for path, expected in [
            ('src/serving/text/model/cpp/text_model.cpp', llms),
            ('src/ext/text.hpp', llms),
            # Two-machine serving and the cache event routes never run on one
            # Devlab device; one LLM covers the single-machine path beside them.
            ('src/serving/text/tp_executor.cpp', {'flash-next-q4'}),
            ('src/serving/api/cache_events_host.cpp', {'flash-next-q4'}),
            ('src/serving/api/router/src/cache_events.rs', {'flash-next-q4'}),
            ('src/ext/tts.hpp', tts | {'yue2-3b'}),  # Music returns TtsAudioBuffer.
            ('src/ext/asr.hpp', asr),
            ('src/ext/image.hpp', {'qwen-image-turbo'}),
            ('src/ext/embeddings.hpp', embedding | rerank),  # Rerank documents are EmbeddingParts.
            ('src/ext/rerank.hpp', rerank),
            ('src/serving/embed/rerank_service.cpp', rerank),
            ('src/serving/audio/cpp/audio_buffer.cpp', asr | tts),
            ('src/serving/media/media_service/src/ffmpeg.rs', {'yue2-3b'}),
            # A crate's shared files select every category of their directory.
            ('src/serving/embed/Cargo.toml', embedding | rerank),
            ('src/serving/embed/src/rerank/service.rs', rerank),
            ('src/serving/vision/src/lib.rs', {'qwen-image-turbo'}),
            ('src/ext/extension_manager/src/store.rs', {'qwen3-asr'})]:
            with self.subTest(path=path):
                self.assertEqual(self.models(path), expected)

    def test_npu_variants_run_beside_their_models(self):
        plan = self.plan('src/platform/npu/host_ops.cpp')
        self.assertEqual({group['profile'] for group in plan['groups']},
                         {'embedding-gemma2-npu/npu', 'qwen3-asr-npu/npu', 'qwen3-tts-custom-npu/npu'})
        embedding = [g for g in plan['groups'] if g['profile'].startswith('embedding')][0]
        self.assertEqual(embedding['suites'], ['embedding-text', 'embedding-images', 'embedding-audio',
                                               'embedding-video'])
        args = devlab_run.service_args('qwen3-asr-npu', Path('/head'), Path('/base'),
                                       {'asr': '/asr'}, Path('/out'))
        self.assertEqual(args[-1], '--npu')
        self.assertNotIn('--npu', devlab_run.service_args('qwen3-asr', Path('/head'), Path('/base'),
                                                          {'asr': '/asr'}, Path('/out')))
        # The speed arms serve the same NPU configuration as the correctness run.
        assets = {'asr': '/asr'}
        self.assertEqual(devlab_models.service_command('qwen3-asr-npu', Path('/gufo'), assets,
                                                       Path('/audio'), 'phases')[-1], '--npu')
        self.assertNotIn('--npu', devlab_models.service_command('qwen3-asr', Path('/gufo'), assets,
                                                                Path('/audio'), 'phases'))

    def test_prs_run_the_release_suite_set(self):
        for tier in ('pr', 'full'):
            plan = self.plan('src/models/embedding_gemma2/video_processor.cpp', 'src/runtime/sampling/sampling.cpp', tier=tier)
            embedding = next(group for group in plan['groups'] if group['profile'].startswith('embedding'))
            self.assertEqual(embedding['suites'],
                             ['embedding-text', 'embedding-images', 'embedding-audio', 'embedding-video'])
            self.assertFalse(plan['release_only'])
            self.assertEqual(plan['suite_tier'], 'full')
            self.assertIn('reasoning-budget', {suite for group in plan['groups'] for suite in group['suites']})
        # Image generation alone keeps a PR smoke representative.
        self.assertEqual(self.plan('src/models/qwen_image_21/image.cpp')['groups'][0]['suites'], ['image-smoke'])

    def test_full_tts_and_optional_ar(self):
        self.assertEqual(self.models('src/models/qwen3_tts/config.cpp', tier='full'),
                         {'qwen3-tts-base', 'qwen3-tts-custom', 'qwen3-tts-design', 'qwen3-tts-custom-npu'})
        self.assertEqual(self.plan('src/models/qwen_image_21/image.cpp')['groups'][0]['suites'], ['image-smoke'])
        image = self.plan('src/models/qwen_image_21/image.cpp', tier='full')
        self.assertEqual({model['id'] for model in image['models']}, {'qwen-image-turbo', 'qwen-image'})
        self.assertEqual({group['suites'][0] for group in image['groups']}, {'image-http'})
        self.assertIn('*.denoise_ms', image['models'][0]['timing_checks'])
        plan = self.plan('src/models/deepseek41flash/model.cpp', ar=True)
        self.assertEqual({g['profile'] for g in plan['groups']}, {'deepseek41/off', 'deepseek41/dspark'})
        self.assertEqual(self.models('docs/README.md', benchmark=True), {'flash-next-q4'})

    def test_timing_gates_follow_production_changes(self):
        metadata = self.plan('tests/functional/devlab_run.py')
        self.assertTrue(all(not model['timing_checks'] for model in metadata['models']))
        production = self.plan('src/runtime/sampling/sampling.cpp')
        self.assertIn('*.predicted_ms', production['models'][0]['timing_checks'])
        self.assertNotIn('startup.*', production['models'][0]['timing_checks'])

    def test_dependency_downloads_are_plan_scoped(self):
        self.assertEqual(devlab_models.asset_keys(self.plan('src/serving/audio/src/speech.rs'), self.data),
                         ['asr', 'tts-base', 'tts-custom', 'tts-design'])
        self.assertEqual(devlab_models.asset_keys(self.plan('src/models/deepseek41flash/model.cpp'), self.data),
                         ['deepseek41', 'deepseek41-dspark'])
        self.assertEqual(devlab_models.asset_keys(self.plan('src/serving/vision/image_service/src/service.rs'), self.data),
                         ['image-turbo'])
        self.assertEqual(devlab_models.asset_keys(self.plan('docs/server.md'), self.data), [])
        for asset in self.data['assets'].values():
            self.assertRegex(asset['revision'], r'^[0-9a-f]{40}$')

    def test_generic_llm_commands_keep_drafts_and_capabilities(self):
        assets = {key: '/weights/' + key for key in self.data['assets']}
        for key, draft, preset in [('qwen27-q4', '--dflash-model', 'qwen38'),
                                    ('deepseek41', '--dspark-model', 'deepseek41')]:
            plan = self.plan('src/models/qwen/engine.cpp' if key.startswith('qwen') else
                             'src/models/deepseek41flash/model.cpp')
            args = cluster.command(plan['groups'][0], Path('/gufo'), None, Path('/out'), assets)
            self.assertIn(draft, args)
            self.assertEqual(args[args.index('--sampling-preset')+1], preset)
            self.assertIn('--mmproj', args)
            self.assertIn('--record-baseline', args)
            # Qwen27's ~650 MB checkpoints need a larger cache restart budget.
            runner = args[:args.index('--')]
            self.assertEqual('--cache-disk-bytes' in runner, key.startswith('qwen'))
            self.assertNotIn('--cache-disk-bytes', args[args.index('--'):])

    def test_tts_evaluator_is_merge_base_and_fixture_is_packaged(self):
        assets = {key: '/weights/' + key for key in self.data['assets']}
        command = devlab_run.service_args('qwen3-tts-base', Path('/head'), Path('/base'), assets, Path('/out'))
        self.assertEqual(command[command.index('--asr-binary')+1], '/base')
        fixture = devlab_models.HERE / 'fixtures/audio'
        self.assertEqual({p.name for p in fixture.iterdir() if p.suffix in ('.wav', '.txt')},
                         {'clear-english-voice.wav', 'clear-english-voice.txt'})
        self.assertEqual(hashlib.sha256((fixture / 'clear-english-voice.wav').read_bytes()).hexdigest(),
                         '41ff28fbea935f45dae8a760100609bf39a64dccbedc742edb4f0711d516ef5a')


class ExecutionTest(unittest.TestCase):
    def test_ephemeral_download_fetches_only_selected_assets_and_checks_required_files(self):
        data = devlab_models.registry()
        plan = devlab_plan.select(['src/serving/api/router/src/transcription.rs'], data)
        fetched = []
        def snapshot(**kwargs):
            fetched.append(kwargs)
            for name in data['assets']['asr']['required']:
                path = kwargs['local_dir'] / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(b'fixture')
        with tempfile.TemporaryDirectory() as directory, patch.dict(sys.modules, {
                'huggingface_hub': SimpleNamespace(snapshot_download=snapshot)}):
            paths = devlab_models.download(plan, Path(directory), data)
            self.assertEqual(set(paths), {'asr'})
            self.assertEqual(len(fetched), 1)
            self.assertEqual(fetched[0]['revision'], data['assets']['asr']['revision'])
            (Path(paths['asr']) / 'config.json').unlink()
            with patch.dict(sys.modules, {'huggingface_hub': SimpleNamespace(snapshot_download=lambda **kw: None)}):
                with self.assertRaises(FileNotFoundError):
                    devlab_models.download(plan, Path(directory), data)

    def test_model_failure_does_not_hide_other_models_or_speed(self):
        plan = devlab_plan.select(['src/serving/api/router/src/transcription.rs', 'src/models/embedding_gemma2/model.cpp'],
                                  suites_only(devlab_models.registry()))
        plan.update(base='a'*40, head='b'*40)
        calls = []
        def run(args, **kwargs):
            calls.append(args)
            output = Path(args[args.index('--output')+1])
            if args[1].endswith('model_services.py'):
                output.mkdir()
                failed = args[2] == 'asr'
                (output/'report.json').write_text(json.dumps({'status': 'failed' if failed else 'passed'}))
                return subprocess.CompletedProcess(args, int(failed))
            output.write_text(json.dumps({'arms': [{'revision': side} for side in ('base','head','base','head')],
                'settings': {'repeats': 2}, 'revisions': {'base': plan['base'], 'head': plan['head']},
                'phases': [{'key': 'short.server_ms'}, {'key': 'startup.listen', 'checked': False}]}))
            return subprocess.CompletedProcess(args, 0)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            assets = root/'assets.json'
            assets.write_text(json.dumps({'asr': '/asr', 'embedding': '/embedding'}))
            with patch('devlab_run.subprocess.run', side_effect=run):
                code = devlab_run.execute(plan, Path('/head'), Path('/base'), assets,
                                          root/'results', root/'report', root/'logs')
            observed = json.loads((root/'report/summary.json').read_text())
            timing = json.loads((root/'report/qwen3-asr.phases.json').read_text())
            self.assertTrue(timing['phases'][0]['checked'])
            self.assertFalse(timing['phases'][1]['checked'])
        self.assertEqual(code, 1)
        self.assertEqual(len(calls), 4)
        self.assertEqual([item['correctness'] for item in observed['models']], ['passed', 'failed'])
        self.assertTrue(all(item['timing'] == 'passed' for item in observed['models']))
        self.assertEqual(len(observed['groups']), 2)

    def test_correctness_uses_the_checked_binary_and_timing_the_release_builds(self):
        plan = devlab_plan.select(['src/models/qwen38_flash_next/engine.cpp', 'src/models/qwen3_asr/model.cpp'],
                                  suites_only(devlab_models.registry()))
        plan.update(base='a'*40, head='b'*40)
        calls, servers = [], []
        def run(args, **kwargs):
            calls.append(args)
            output = Path(args[args.index('--output')+1])
            if args[1].endswith('model_services.py'):
                output.mkdir()
                (output/'report.json').write_text(json.dumps({'status': 'passed'}))
            return subprocess.CompletedProcess(args, 0)
        def execute(subplan, binary, *rest):
            servers.append(binary)
            output = rest[1]
            output.mkdir(parents=True)
            (output/'summary.json').write_text(json.dumps({'groups': []}))
            return 0
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            assets = root/'assets.json'
            assets.write_text(json.dumps({key: '/' + key for key in devlab_models.registry()['assets']}))
            with patch('devlab_run.subprocess.run', side_effect=run), \
                    patch('devlab_run.cluster.execute', side_effect=execute):
                devlab_run.execute(plan, Path('/head'), Path('/base'), assets, root/'results', root/'report',
                                   root/'logs', check_binary=Path('/checked'))
            summary = json.loads((root/'report/summary.json').read_text())
        self.assertEqual(summary['correctness_binary'], 'checked')
        self.assertEqual(servers, [Path('/checked')])
        service = next(args for args in calls if args[1].endswith('model_services.py'))
        self.assertEqual(service[service.index('--binary')+1], '/checked')
        # Paired timing compares the release builds of the PR and main.
        phases = [args for args in calls if args[1].endswith(('phases.py', 'service_phases.py'))]
        self.assertEqual(len(phases), 2)
        for args in phases:
            self.assertEqual(args[args.index('--head-binary')+1], '/head')
            self.assertEqual(args[args.index('--base-binary')+1], '/base')
            self.assertIn('--timing-checks', args)


class ShardTest(unittest.TestCase):
    TABLE = {'schema': 1, 'default_suite_s': 60, 'default_load_s': 30, 'default_timing_s': 300,
             'models': {'flash-next-q4': {'load_s': 20, 'timing_s': 200,
                                          'suites': {'cache': 300, 'tools': 200, 'discovery': 1}},
                        'qwen3-asr': {'timing_s': 100, 'suites': {'asr-http': 60}},
                        'embedding-gemma2': {'timing_s': 100, 'suites': {'embedding-smoke': 30}}}}

    def plan(self, *paths, tier='full'):
        plan = devlab_plan.select(paths, suites_only(devlab_models.registry()), tier)
        plan.update(base='a' * 40, head='b' * 40)
        return plan

    @staticmethod
    def parts(shards, model):
        return [part for row in shards for part in row['parts'] if part['model'] == model]

    def test_model_new_on_the_change_has_no_timing_arm(self):
        # The base revision cannot serve a model the change adds: nothing to time.
        data = suites_only(devlab_models.registry())
        plan = devlab_plan.select(['src/models/inkling2/runner.cpp'], data, 'full',
                                  base_models={key: model for key, model in data['models'].items()
                                               if key != 'inkling-2-mini'})
        plan.update(base='a' * 40, head='b' * 40)
        selection = next(row for row in plan['models'] if row['id'] == 'inkling-2-mini')
        self.assertTrue(selection['new'])
        self.assertEqual(selection['timing_checks'], [])
        parts = self.parts(devlab_plan.shard(plan, self.TABLE), 'inkling-2-mini')
        self.assertTrue(parts)
        self.assertFalse(any(part['timing'] for part in parts))
        self.assertTrue(any(part['groups'] for part in parts))

    def test_model_whose_mode_the_change_switches_has_no_timing_arm(self):
        # The base revision's runner may not serve the new mode: nothing to time.
        data = suites_only(devlab_models.registry())
        base = {**data['models'], 'inkling-2-mini': {**data['models']['inkling-2-mini'], 'mode': 'dspark'}}
        plan = devlab_plan.select(['src/models/inkling2/runner.cpp'], data, 'full', base_models=base)
        selection = next(row for row in plan['models'] if row['id'] == 'inkling-2-mini')
        self.assertIn('dspark', selection['new'])
        self.assertEqual(selection['timing_checks'], [])
        unchanged = devlab_plan.select(['src/models/inkling2/runner.cpp'], data, 'full',
                                       base_models=data['models'])
        selection = next(row for row in unchanged['models'] if row['id'] == 'inkling-2-mini')
        self.assertNotIn('new', selection)

    def test_loom_has_no_timing_arm(self):
        shards = devlab_plan.shard(self.plan('src/models/loom/loom_runner.cpp'), self.TABLE)
        parts = self.parts(shards, 'loom-qwen3.5-2b')
        self.assertEqual([part['timing'] for part in parts], [False])

    def test_every_suite_runs_once_within_budget(self):
        plan = self.plan('src/models/qwen38_flash_next/engine.cpp', 'src/models/qwen3_asr/model.cpp',
                         'src/models/embedding_gemma2/model.cpp', tier='pr')
        shards = devlab_plan.shard(plan, self.TABLE, budget=720)
        for group in plan['groups']:
            planned = [suite for row in shards for part in row['parts'] for server in part['groups']
                       if (server['profile'], server['configuration']) == (group['profile'], group['configuration'])
                       for suite in server['suites']]
            self.assertEqual(sorted(planned), sorted(group['suites']))
        # Each model times once, on one device; a shard names each model once.
        for model in ('flash-next-q4', 'qwen3-asr', 'embedding-gemma2'):
            self.assertEqual(sum(part['timing'] for part in self.parts(shards, model)), 1)
        for row in shards:
            self.assertEqual(len(row['parts']), len({part['model'] for part in row['parts']}))
            # A suite costlier than the budget still runs, alone.
            self.assertTrue(row['seconds'] <= 720 or sum(len(server['suites']) for part in row['parts']
                                                         for server in part['groups']) == 1)
        # Short service models share a device; an LLM never shares with another model.
        services = [row for row in shards if {'qwen3-asr', 'embedding-gemma2'} & {p['model'] for p in row['parts']}]
        self.assertEqual(len(services), 1)
        self.assertEqual({p['model'] for p in services[0]['parts']}, {'qwen3-asr', 'embedding-gemma2'})
        llm = [row for row in shards if any(part['model'] == 'flash-next-q4' for part in row['parts'])]
        self.assertTrue(all(len(row['parts']) == 1 for row in llm))
        self.assertGreater(len(llm), 1)
        # Suites that read server-wide cache state get a server of their own.
        servers = [server for part in self.parts(shards, 'flash-next-q4') for server in part['groups']]
        for suite in ('cache', 'batch', 'tool-images'):
            self.assertIn([suite], [server['suites'] for server in servers])
        names = [(server['configuration'], server.get('server')) for server in servers]
        self.assertEqual(len(names), len(set(names)))
        self.assertEqual(len({row['id'] for row in shards}), len(shards))

    @staticmethod
    def capped(data, model, cap):
        """The registry with `model`'s max_jobs set to `cap`, or removed for None."""
        entry = {key: value for key, value in data['models'][model].items() if key != 'max_jobs'}
        return {**data, 'models': {**data['models'], model: {
            **entry, **({'max_jobs': cap} if cap is not None else {})}}}

    def test_cache_fill_pool_shares_one_server_and_deepseek_splits_into_two_jobs(self):
        data = suites_only(devlab_models.registry())
        plan = devlab_plan.select(['src/runtime/sampling/sampling.cpp', 'src/models/deepseek41flash/engine.cpp'],
                                  data, 'pr')
        # Each DeepSeek device fetches 280 GB of weights; max_jobs 2 bounds them.
        self.assertEqual(data['models']['deepseek41'].get('max_jobs'), 2)
        with patch('devlab_plan.registry', return_value=data):
            shards = devlab_plan.shard(plan)
        servers = [server['suites'] for row in shards for part in row['parts']
                   if part['model'] == 'flash-next-q4' for server in part['groups']]
        pool = {'cache-concurrency', 'cache-shared-prefix', 'cache-growth', 'cache-edits'}
        self.assertIn(pool, [set(suites) for suites in servers])
        self.assertFalse(any(pool & set(suites) and set(suites) != pool for suites in servers))
        deepseek = [row for row in shards if any(part['model'] == 'deepseek41' for part in row['parts'])]
        self.assertEqual([row['id'] for row in deepseek], ['deepseek41-1', 'deepseek41-2'])
        for row in deepseek:
            self.assertLessEqual(row['seconds'], devlab_plan.SHARD_BUDGET_S)
        # Every suite runs once, isolated suites on servers of their own, and
        # the paired timing arms on one device.
        parts = self.parts(deepseek, 'deepseek41')
        planned = [server['suites'] for part in parts for server in part['groups']]
        expected = [suite for group in plan['groups'] if group['profile'].startswith('deepseek41/')
                    for suite in group['suites']]
        self.assertEqual(sorted(suite for suites in planned for suite in suites), sorted(expected))
        for suite in ('cache', 'batch', 'prefill-scheduling', 'cache-bridge'):
            self.assertIn([suite], planned)
        self.assertEqual(sum(part['timing'] for part in parts), 1)
        self.assertFalse(any(part.get('ctest') for part in parts))

    def test_max_jobs_caps_a_model_past_the_budget(self):
        data = suites_only(devlab_models.registry())
        plan = devlab_plan.select(['src/models/deepseek41flash/engine.cpp'], data, 'pr')
        budget = 300

        def jobs(cap):
            with patch('devlab_plan.registry', return_value=self.capped(data, 'deepseek41', cap)):
                return [row for row in devlab_plan.shard(plan, budget=budget)
                        if any(part['model'] == 'deepseek41' for part in row['parts'])]
        manifest = json.loads((devlab_plan.HERE / 'impact.json').read_text())
        isolation = {name: suite['isolation'] for name, suite in manifest['suites'].items()
                     if suite.get('isolation', 'shared') != 'shared'}
        pieces = devlab_plan.units(plan, devlab_plan.costs(), budget, isolation)
        largest = max(row['seconds'] for row in pieces)
        cold = max(row.get('cold', 0) for row in pieces)
        uncapped = jobs(None)
        self.assertGreater(len(uncapped), 3)
        # max_jobs 1 keeps all the work on one device, past the budget.
        single = jobs(1)
        self.assertEqual([row['id'] for row in single], ['deepseek41'])
        self.assertGreater(single[0]['seconds'], budget)
        # max_jobs N spreads it over exactly N jobs, the timing arms on one.
        for cap in (2, 3):
            with self.subTest(cap=cap):
                capped = jobs(cap)
                self.assertEqual([row['id'] for row in capped], [f'deepseek41-{n}' for n in range(1, cap + 1)])
                self.assertEqual(sum(part['timing'] for part in self.parts(capped, 'deepseek41')), 1)
                planned = sorted(suite for part in self.parts(capped, 'deepseek41')
                                 for server in part['groups'] for suite in server['suites'])
                self.assertEqual(planned, sorted(suite for part in self.parts(uncapped, 'deepseek41')
                                                 for server in part['groups'] for suite in server['suites']))
                # Least-loaded placement: no job exceeds another by more than the largest piece.
                seconds = [row['seconds'] for row in capped]
                self.assertLessEqual(max(seconds) - min(seconds), largest)
                self.assertAlmostEqual(sum(seconds) - cap * cold, single[0]['seconds'] - cold)
        # A cap the budget does not reach changes nothing.
        self.assertEqual(jobs(len(uncapped) + 1), uncapped)
        for cap in (0, '2', True, 1.5):
            with self.subTest(cap=cap), self.assertRaisesRegex(ValueError, 'max_jobs must be a positive integer'):
                devlab_plan.select(['src/models/deepseek41flash/engine.cpp'],
                                   self.capped(data, 'deepseek41', cap), 'pr')

    def test_order_seed_reaches_the_runner(self):
        plan = self.plan('src/models/qwen38_flash_next/engine.cpp')
        assets = {key: '/weights/' + key for key in devlab_models.registry()['assets']}
        args = cluster.command(plan['groups'][0], Path('/gufo'), None, Path('/out'), assets, 1234)
        self.assertEqual(args[args.index('--order-seed') + 1], '1234')
        self.assertLess(args.index('--order-seed'), args.index('--'))
        self.assertNotIn('--order-seed', cluster.command(plan['groups'][0], Path('/gufo'), None,
                                                         Path('/out'), assets))

    def test_benchmark_runs_only_where_flash_next_is_timed(self):
        plan = self.plan('src/models/qwen38_flash_next/engine.cpp', 'src/models/qwen3_asr/model.cpp', tier='pr')
        plan['benchmark'] = True
        plan['shards'] = devlab_plan.shard(plan, self.TABLE, budget=400)
        assets = {key: '/weights/' + key for key in devlab_models.registry()['assets']}
        for row in plan['shards']:
            calls = []
            def run(args, **kwargs):
                calls.append(args)
                if '--output' in args:
                    output = Path(args[args.index('--output') + 1])
                    if args[1].endswith(('phases.py', 'service_phases.py')):
                        output.write_text('{}')
                return subprocess.CompletedProcess(args, 0)
            with tempfile.TemporaryDirectory() as directory, \
                    patch('devlab_run.subprocess.run', side_effect=run), \
                    patch('devlab_run.cluster.execute', return_value=0):
                root = Path(directory)
                (root / 'assets.json').write_text(json.dumps(assets))
                try:
                    devlab_run.execute(plan, Path('/head'), Path('/base'), root / 'assets.json',
                                       root / 'results', root / 'report', root / 'logs', row['id'])
                except (OSError, KeyError, ValueError):
                    pass
            bench = [args[0] for args in calls if len(args) > 1 and args[1] == 'bench']
            timed = any(part['model'] == 'flash-next-q4' and part['timing'] for part in row['parts'])
            self.assertEqual(bench, ['/base', '/head'] if timed else [], row['id'])

    def test_shard_runs_only_its_part(self):
        plan = self.plan('src/models/qwen38_flash_next/engine.cpp', 'src/models/qwen3_asr/model.cpp',
                         'src/models/embedding_gemma2/model.cpp', tier='pr')
        plan['shards'] = devlab_plan.shard(plan, self.TABLE, budget=400)
        for row in plan['shards']:
            observed = devlab_run.jobs(plan, row['id'])
            self.assertEqual([(selection['id'], groups, timing, ctest) for selection, groups, timing, ctest in observed],
                             [(part['model'], part['groups'], part['timing'], part.get('ctest', False))
                              for part in row['parts']])
        with self.assertRaises(ValueError):
            devlab_run.jobs(plan, 'no-such-shard')

    def write_shard(self, root, row, status='passed', phases=True):
        directory = root / 'shards' / row['id']
        directory.mkdir(parents=True)
        groups, items = [], []
        for part in row['parts']:
            groups += [{**group, 'status': status, 'exit_code': int(status != 'passed'), 'command': ['run'],
                        **({'failures': {group['suites'][0]: 'broken'}, 'log_tail': 'tail'}
                           if status != 'passed' else {})} for group in part['groups']]
            items.append({'id': part['model'], 'reasons': [],
                          'correctness': status if part['groups'] else 'skipped',
                          'timing': 'passed' if part['timing'] else 'skipped'})
            if part['timing'] and phases:
                (directory / (part['model'] + '.phases.json')).write_text('{"phases": []}')
        (directory / 'summary.json').write_text(json.dumps({'schema': 2, 'shard': row['id'], 'groups': groups,
                                                            'models': items, 'status': status}))

    def test_merge_recombines_groups_and_flags_missing_shards(self):
        import devlab_merge
        plan = self.plan('src/models/qwen38_flash_next/engine.cpp', 'src/models/qwen3_asr/model.cpp')
        plan['shards'] = devlab_plan.shard(plan, self.TABLE, budget=400)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for row in plan['shards']:
                self.write_shard(root / 'in', row)
            merged = devlab_merge.merge(plan, root / 'in', root / 'out')
            self.assertEqual(merged['status'], 'passed')
            self.assertEqual([(row['profile'], row['configuration'], row['suites']) for row in merged['groups']],
                             [(row['profile'], row['configuration'], row['suites']) for row in plan['groups']])
            self.assertTrue((root / 'out' / 'flash-next-q4.phases.json').is_file())
            self.assertEqual([(item['correctness'], item['timing']) for item in merged['models']],
                             [('passed', 'passed')] * 2)
            # One failed and one missing correctness shard; the ASR shard (with its timing) missing.
            llm = [row for row in plan['shards'] if row['parts'][0]['model'] == 'flash-next-q4'
                   and not any(part['timing'] for part in row['parts'])]
            asr = next(row for row in plan['shards'] if row['parts'][0]['model'] == 'qwen3-asr')
            for row in (llm[0], llm[1], asr):
                shutil.rmtree(root / 'in' / 'shards' / row['id'])
            self.write_shard(root / 'in', llm[0], status='failed')
            merged = devlab_merge.merge(plan, root / 'in', root / 'out2')
        flash, asr_item = merged['models']
        self.assertEqual((flash['correctness'], flash['timing']), ('error', 'passed'))
        self.assertIn(llm[1]['id'], flash['error'])
        self.assertEqual((asr_item['correctness'], asr_item['timing']), ('error', 'error'))
        failed = [row for row in merged['groups'] if row['status'] != 'passed']
        self.assertTrue(any('broken' in row['failures'].values() for row in failed))
        self.assertTrue(any('Missing suites' in (row['error'] or '') or 'no summary' in (row['error'] or '')
                            for row in failed))
        self.assertEqual(merged['status'], 'failed')

    def test_rerun_attempts_replace_only_their_shards(self):
        import devlab_merge
        plan = self.plan('src/models/qwen38_flash_next/engine.cpp', tier='pr')
        plan['shards'] = devlab_plan.shard(plan, self.TABLE, budget=400)
        first, second = plan['shards'][:2]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for row in plan['shards']:
                attempts = ((1, 'failed'), (2, 'passed')) if row is second else ((1, 'passed'),)
                for attempt, status in attempts:
                    self.write_shard(root / 'artifacts' / f"functional-report-{row['id']}-{attempt}", row, status)
            devlab_merge.collect(plan, root / 'artifacts', root / 'results')
            merged = devlab_merge.merge(plan, root / 'results', root / 'out')
        self.assertEqual(merged['status'], 'passed')
        self.assertEqual(set(merged['shards'].values()), {'passed'})

    def test_a_lone_report_artifact_unpacked_without_its_directory_is_collected(self):
        # download-artifact v8 (#1951) unpacks a pattern matching one artifact
        # straight into its path; PR #1983's single-shard run then read as missing.
        import devlab_merge
        plan = self.plan('src/models/embedding_gemma2/model.cpp', tier='pr')
        plan['shards'] = devlab_plan.shard(plan, self.TABLE)
        self.assertEqual(len(plan['shards']), 1)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.write_shard(root / 'artifacts', plan['shards'][0])
            devlab_merge.collect(plan, root / 'artifacts', root / 'results')
            merged = devlab_merge.merge(plan, root / 'results', root / 'out')
        self.assertEqual(merged['status'], 'passed')
        self.assertEqual(set(merged['shards'].values()), {'passed'})

    def test_an_untimed_model_passes_without_speed_evidence(self):
        import devlab_merge
        plan = self.plan('src/models/loom/loom_runner.cpp')
        plan['shards'] = devlab_plan.shard(plan, self.TABLE)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for row in plan['shards']:
                self.write_shard(root / 'in', row)
            merged = devlab_merge.merge(plan, root / 'in', root / 'out')
            self.assertEqual(merged['status'], 'passed')
            args = SimpleNamespace(authorize='success', smoke='success', benchmark=False,
                                   results=root / 'out', run_url='https://run')
            state, _, comment = report.render_models(args, plan, merged)
            self.assertEqual(state, 'success')
            self.assertIn('| not timed |', comment)
            # Correctness still gates it.
            merged['models'][0]['correctness'] = 'error'
            self.assertEqual(report.render_models(args, plan, merged)[0], 'error')


class GpuTestsTest(unittest.TestCase):
    """A model's CTest labels run from the checked bundle when its private paths change."""
    QWEN27 = 'src/models/qwen/engine.cpp'
    # Qwen27 stands in for an LLM whose GPU tests take its pinned target and drafter.
    CTEST = [{'labels': ['qwen27-gpu'], 'rules': ['private-qwen27'],
              'environment': {'GUFO_TEST_MODEL': 'target', 'GUFO_TEST_DRAFT_MODEL': 'draft'}}]

    def registry(self):
        data = devlab_models.registry()
        return {**data, 'models': {**data['models'],
                                   'qwen27-q4': {**data['models']['qwen27-q4'], 'ctest': self.CTEST}}}

    def plan(self, *paths, tier='pr', data=None):
        plan = devlab_plan.select(paths, data or self.registry(), tier)
        plan.update(base='a' * 40, head='b' * 40)
        return plan

    def test_private_paths_and_release_runs_select_the_label(self):
        plan = self.plan(self.QWEN27)
        qwen27 = next(model for model in plan['models'] if model['id'] == 'qwen27-q4')
        self.assertEqual(qwen27['ctest']['labels'], ['qwen27-gpu'])
        self.assertEqual(set(qwen27['ctest']['environment']), {'GUFO_TEST_MODEL', 'GUFO_TEST_DRAFT_MODEL'})
        # A shared change selects Qwen27's suites, not its GPU tests, outside release runs.
        shared = self.plan('src/serving/text/text_model_runner.cpp')
        qwen27 = next(model for model in shared['models'] if model['id'] == 'qwen27-q4')
        self.assertNotIn('ctest', qwen27)
        release = self.plan('src/serving/text/text_model_runner.cpp', tier='full')
        self.assertTrue(any(model.get('ctest') for model in release['models'] if model['id'] == 'qwen27-q4'))

    def test_the_reranker_runs_its_gpu_tests_on_its_own_paths(self):
        data = devlab_models.registry()
        plan = self.plan('src/models/qwen3_reranker/model.cpp', data=data)
        self.assertEqual([(model['id'], model['ctest']['labels']) for model in plan['models'] if model.get('ctest')],
                         [('qwen3-reranker-0.6b', ['qwen3-reranker-gpu'])])
        parts = [part for row in devlab_plan.shard(plan) for part in row['parts'] if part.get('ctest')]
        self.assertEqual([part['model'] for part in parts], ['qwen3-reranker-0.6b'])
        # Its model directory comes from the pinned asset.
        selection = next(model for model in plan['models'] if model.get('ctest'))
        args = devlab_run.ctest_args(selection, Path('/checked'), {'reranker': '/weights/reranker'}, Path('/out'))
        self.assertEqual(args[args.index('--label') + 1], 'qwen3-reranker-gpu')
        self.assertIn('GUFO_QWEN3_RERANKER_MODEL=/weights/reranker', args)

    def labels(self, *paths, tier='pr'):
        plan = self.plan(*paths, tier=tier, data=devlab_models.registry())
        return {model['id']: model['ctest']['labels'] for model in plan['models'] if model.get('ctest')}

    def test_each_group_runs_on_its_own_rules(self):
        # A change outside any model runs the core GPU tests once, on the Flash-Next job.
        self.assertEqual(self.labels('src/serving/api/http_server.cpp'), {'flash-next-q4': ['core-gpu']})
        self.assertEqual(self.labels('src/runtime/mem/region.cpp'), {'flash-next-q4': ['core-gpu']})
        # A qwen4exp kernel change runs the family kernel tests, not Flash-Next's weight-backed tests.
        self.assertEqual(self.labels('src/families/qwen/qwen4exp_engine/rocm/dflash2.hip'),
                         {'flash-next-q4': ['qwen4exp-kernels']})
        self.assertEqual(self.labels('src/models/qwen38_flash_next/engine.cpp'),
                         {'flash-next-q4': ['qwen38-flash-next-gpu']})
        # Qwen4exp links the shared Qwen kernels: Qwen27's job runs both sets for them.
        self.assertEqual(self.labels('src/families/qwen/kernels/gemv.hip'),
                         {'qwen27-q4': ['qwen27b-gpu', 'qwen4exp-kernels']})
        # A label two selected models carry runs once.
        self.assertEqual(self.labels('src/families/qwen/kernels/gemv.hip',
                                     'src/families/qwen/qwen4exp_engine/rocm/dflash2.hip'),
                         {'flash-next-q4': ['qwen4exp-kernels'], 'qwen27-q4': ['qwen27b-gpu']})
        self.assertEqual(self.labels('src/models/embedding_gemma2/model.cpp'),
                         {'embedding-gemma2': ['embedding-gemma2-gpu']})
        self.assertEqual(self.labels('docs/internal/testing.md'), {})

    def test_slow_groups_run_on_release_runs_only(self):
        # A model's own PR runs its fast weight-backed tests; the slow ones wait for release runs.
        self.assertEqual(self.labels('src/models/qwen38_flash_next/engine.cpp', 'src/models/qwen/engine.cpp'),
                         {'flash-next-q4': ['qwen38-flash-next-gpu'], 'qwen27-q4': ['qwen27b-gpu']})
        release = self.labels('src/models/qwen38_flash_next/engine.cpp', 'src/models/qwen/engine.cpp', tier='full')
        self.assertIn('qwen38-flash-next-gpu-slow', release['flash-next-q4'])
        self.assertIn('qwen27b-gpu-slow', release['qwen27-q4'])
        self.assertEqual(self.labels('src/models/deepseek41flash/model.cpp'), {'deepseek41': ['deepseek41flash-gpu']})
        release = self.labels('src/models/deepseek41flash/model.cpp', tier='full')
        self.assertIn('deepseek41flash-gpu-slow', release['deepseek41'])
        data = devlab_models.registry()
        missing = {**data, 'models': {**data['models'], 'qwen27-q4': {
            **data['models']['qwen27-q4'], 'ctest': [{'labels': ['qwen27-gpu']}]}}}
        with self.assertRaisesRegex(ValueError, 'needs labels and a rules list'):
            devlab_plan.select(['src/models/qwen/engine.cpp'], missing)

    def test_release_runs_carry_every_selected_models_labels_once(self):
        data = devlab_models.registry()
        selected = self.labels('src/serving/api/http_server.cpp', tier='full')
        self.assertGreater(len(selected), 5)
        ran = [label for labels in selected.values() for label in labels]
        self.assertEqual(len(ran), len(set(ran)))
        for key in selected:
            carried = {label for group in data['models'][key]['ctest'] for label in group['labels']}
            self.assertLessEqual(carried - set(ran), set(), key)

    def test_groups_name_known_rules(self):
        data = devlab_models.registry()
        broken = {**data, 'models': {**data['models'], 'qwen27-q4': {
            **data['models']['qwen27-q4'], 'ctest': [{'labels': ['qwen27-gpu'], 'rules': ['private-qwen72']}]}}}
        with self.assertRaisesRegex(ValueError, 'unknown CTest rules private-qwen72'):
            devlab_plan.select(['src/models/qwen/engine.cpp'], broken)

    def test_measured_label_costs_size_the_job(self):
        table = {'default_ctest_s': 900, 'ctest_label_s': {'core-gpu': 25, 'qwen4exp-kernels': 90},
                 'models': {'qwen27-q4': {'ctest_s': 400}}}
        self.assertEqual(devlab_plan.ctest_cost(table, 'flash-next-q4', ['core-gpu', 'qwen4exp-kernels']), 115)
        # A label without a measurement falls back to the model's observed run, then the default.
        self.assertEqual(devlab_plan.ctest_cost(table, 'qwen27-q4', ['qwen27b-gpu']), 400)
        self.assertEqual(devlab_plan.ctest_cost(table, 'inkling-2-mini', ['inkling2-gpu']), 900)

    def test_the_store_links_target_and_drafter_assets_as_gufo_model_installs_them(self):
        model = devlab_models.registry()['models']['flash-next-q4']
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            target, draft = root / 'target', root / 'draft'
            (target / 'UD-Q4_K_XL').mkdir(parents=True)
            (target / 'UD-Q4_K_XL/a.gguf').write_text('a')
            (target / 'README.md').write_text('target')
            (target / '.cache').mkdir()
            draft.mkdir()
            (draft / model['draft']).write_text('d')
            (draft / 'README.md').write_text('draft')
            selection = {'id': 'flash-next-q4', 'ctest': {'labels': ['qwen38-flash-next-gpu'],
                                                          'environment': {'GUFO_MODELS_DIR': 'store',
                                                                          'GUFO_OTHER_MODELS_DIR': 'store'}}}
            assets = {model['asset']: str(target), model['draft_asset']: str(draft)}
            args = devlab_run.ctest_args(selection, Path('/checked'), assets, Path('/out'), root / 'store')
            # Two variables naming the store share one directory.
            self.assertIn(f"GUFO_MODELS_DIR={root / 'store'}", args)
            self.assertIn(f"GUFO_OTHER_MODELS_DIR={root / 'store'}", args)
            entry = root / 'store' / model['store']
            self.assertEqual(sorted(path.name for path in entry.iterdir()),
                             sorted(['UD-Q4_K_XL', 'README.md', model['draft']]))
            self.assertEqual((entry / 'UD-Q4_K_XL/a.gguf').read_text(), 'a')
            self.assertEqual((entry / 'README.md').read_text(), 'target')
            self.assertEqual((entry / model['draft']).read_text(), 'd')

    def test_a_runner_change_runs_every_model_but_no_gpu_tests(self):
        plan = self.plan('tests/functional/devlab_run.py', data=devlab_models.registry())
        self.assertFalse([model['id'] for model in plan['models'] if model.get('ctest')])
        self.assertIn('qwen27-q4', [model['id'] for model in plan['models']])

    def test_gpu_test_sources_run_gpu_tests_without_suites(self):
        data = devlab_models.registry()
        plan = self.plan('tests/runtime/hip/arch_product_test.cpp', data=data)
        self.assertEqual([(model['id'], model['ctest']['labels'], model['timing_checks']) for model in plan['models']],
                         [('flash-next-q4', ['core-gpu'], [])])
        self.assertEqual(plan['groups'], [])
        # The labels' tests need no weights, so none download.
        self.assertEqual(devlab_models.asset_keys(plan, data), [])
        plan['shards'] = devlab_plan.shard(plan)
        self.assertEqual([[(part['model'], part['groups'], part['timing'], part['ctest']) for part in row['parts']]
                          for row in plan['shards']], [[('flash-next-q4', [], False, True)]])
        self.assertEqual([job[1:] for job in devlab_run.jobs(plan)], [([], False, True)])
        # Helpers of the models' weight-backed tests run those too.
        plan = self.plan('tests/support/hip_device_buffer.hpp', data=data)
        self.assertEqual({model['id'] for model in plan['models']}, {'flash-next-q4', 'qwen27-q4', 'embedding-gemma2'})
        self.assertIn('qwen27', devlab_models.asset_keys(plan, data))
        # Another path's suites and speed checks see their own paths only.
        mixed = self.plan('tests/runtime/hip/arch_product_test.cpp', 'src/models/qwen38_flash_next/engine.cpp',
                          'src/models/qwen3_asr/config.cpp', data=data)
        alone = self.plan('src/models/qwen38_flash_next/engine.cpp', 'src/models/qwen3_asr/config.cpp', data=data)
        self.assertEqual(mixed['groups'], alone['groups'])
        flash = next(model for model in mixed['models'] if model['id'] == 'flash-next-q4')
        self.assertEqual(flash['ctest']['labels'], ['core-gpu', 'qwen38-flash-next-gpu'])
        self.assertNotIn('gpu_tests_only', flash)

    def test_shared_qwen_code_runs_its_users_gpu_tests(self):
        self.assertEqual(self.labels('src/families/qwen/draft_vocab/draft_vocab.hpp'), {
            'flash-next-q4': ['qwen38-flash-next-gpu'], 'qwen27-q4': ['qwen27b-gpu'],
            'qwen4-35b-a3b-q4': ['qwen4-35b-a3b-gpu']})
        self.assertEqual(self.labels('src/families/qwen/eager/eager_ops.hip'), {'qwen-image-turbo': ['qwen-image-gpu']})

    def test_every_core_gpu_test_source_directory_runs_them(self):
        root = devlab_models.HERE.parents[1]
        for listing in sorted((root / 'tests').rglob('CMakeLists.txt')):
            if 'core-gpu' in listing.read_text(encoding='utf-8'):
                path = listing.relative_to(root).as_posix()
                with self.subTest(path=path):
                    self.assertIn('core-gpu', self.labels(path).get('flash-next-q4', []))

    def test_gpu_tests_only_rules_need_a_group(self):
        data = devlab_models.registry()
        rules = [{**rule, 'owners': ['qwen3-asr']} if rule['id'] == 'core-gpu-tests' else rule for rule in data['rules']]
        with patch('devlab_models.json.loads', return_value={**data, 'rules': rules}):
            with self.assertRaisesRegex(ValueError, 'core-gpu-tests: qwen3-asr has no CTest group'):
                devlab_models.registry()

    def test_a_gpu_tests_only_model_reports_its_tests(self):
        import devlab_merge
        plan = self.plan('tests/runtime/hip/arch_product_test.cpp', data=devlab_models.registry())
        plan['shards'] = devlab_plan.shard(plan)
        self.assertEqual(len(plan['shards']), 1)
        observed = {'labels': ['core-gpu'], 'status': 'passed', 'tests': [
            {'name': 'arch_product_test', 'status': 'passed', 'seconds': 1.0}]}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            shard = root / 'in/shards' / plan['shards'][0]['id']
            shard.mkdir(parents=True)
            (shard / 'summary.json').write_text(json.dumps({'status': 'passed', 'groups': [], 'models': [
                {'id': 'flash-next-q4', 'correctness': 'passed', 'timing': 'skipped', 'ctest': observed}]}))
            merged = devlab_merge.merge(plan, root / 'in', root / 'out')
            self.assertEqual(merged['status'], 'passed')
            args = SimpleNamespace(authorize='success', smoke='success', benchmark=False,
                                   results=root / 'out', run_url='https://run')
            state, description, comment = report.render_models(args, plan, merged)
            self.assertEqual(state, 'success')
            self.assertEqual(description, 'GPU tests passed on 1 selected models; no suites or speed checks needed')
            self.assertIn('Only GPU tests', comment)
            self.assertIn('1 passed', comment)
            self.assertNotIn('missing', comment)
            # A shard that never reported still fails.
            shutil.rmtree(shard)
            merged = devlab_merge.merge(plan, root / 'in', root / 'out')
            self.assertEqual(report.render_models(args, plan, merged)[0], 'error')

    def test_one_shard_runs_the_tests_where_the_weights_are(self):
        plan = self.plan(self.QWEN27)
        parts = [part for row in devlab_plan.shard(plan) for part in row['parts'] if part.get('ctest')]
        self.assertEqual([part['model'] for part in parts], ['qwen27-q4'])

    def run_shard(self, status, path=QWEN27):
        plan = self.plan(path)
        plan['shards'] = devlab_plan.shard(plan)
        row = next(row for row in plan['shards'] if any(part.get('ctest') for part in row['parts']))
        calls, order = [], []
        def run(args, **kwargs):
            calls.append(args)
            output = Path(args[args.index('--output') + 1])
            if args[1].endswith('ctest_bundle.py'):
                order.append('ctest')
                output.mkdir(parents=True)
                # As ctest_bundle.py: skipped tests alone do not fail a run.
                (output / 'results.json').write_text(json.dumps({
                    'status': 'failed' if status == 'failed' else 'passed', 'tests': [
                    {'name': 'qwen27.target', 'status': status, 'seconds': 1.0, 'log_tail': 'boom'},
                    {'name': 'qwen27.draft', 'status': 'skipped', 'seconds': 1.0}]}))
            elif args[1].endswith('phases.py'):
                output.write_text('{}')
            return subprocess.CompletedProcess(args, 0)
        def execute(subplan, binary, baseline, output, assets):
            order.append('suites')
            output.mkdir(parents=True)
            (output / 'summary.json').write_text(json.dumps({'groups': [
                {**group, 'status': 'passed'} for group in subplan['groups']]}))
            return 0
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            assets = {key: '/weights/' + key for key in devlab_models.registry()['assets']}
            (root / 'assets.json').write_text(json.dumps(assets))
            with patch('devlab_run.subprocess.run', side_effect=run), \
                    patch('devlab_run.cluster.execute', side_effect=execute):
                devlab_run.execute(plan, Path('/head'), Path('/base'), root / 'assets.json', root / 'results',
                                   root / 'report', root / 'logs', row['id'], Path('/checked/gufo'),
                                   Path('/checked'))
            summary = json.loads((root / 'report/summary.json').read_text())
        ctest = next(args for args in calls if args[1].endswith('ctest_bundle.py'))
        # The GPU tests run before any server, while the page cache is the model's.
        self.assertEqual(order[0], 'ctest')
        return plan, summary, ctest

    def test_the_tests_run_from_the_bundle_with_pinned_model_paths(self):
        plan, summary, args = self.run_shard('passed')
        self.assertEqual(args[args.index('--bundle') + 1], '/checked')
        self.assertEqual(args[args.index('--label') + 1], 'qwen27-gpu')
        environment = [args[index + 1] for index, arg in enumerate(args) if arg == '--env']
        model = devlab_models.registry()['models']['qwen27-q4']
        self.assertIn(f"GUFO_TEST_MODEL=/weights/{model['asset']}/{model['target']}", environment)
        self.assertIn(f"GUFO_TEST_DRAFT_MODEL=/weights/{model['draft_asset']}/{model['draft']}", environment)
        item = summary['models'][0]
        self.assertEqual((item['correctness'], item['ctest']['status']), ('passed', 'passed'))

    def test_a_failed_test_fails_correctness_and_is_reported(self):
        plan, summary, _ = self.run_shard('failed')
        item = summary['models'][0]
        self.assertEqual(item['correctness'], 'failed')
        selection = next(model for model in plan['models'] if model['id'] == 'qwen27-q4')
        text = '\n'.join(report.ctest_section(item, selection))
        self.assertIn('`qwen27.target` failed', text)
        self.assertIn('boom', text)
        self.assertIn('1 skipped (`qwen27.draft`)', text)

    def test_skipped_tests_alone_do_not_pass_a_gpu_tests_only_model(self):
        path = 'tests/runtime/hip/arch_product_test.cpp'
        item = self.run_shard('passed', path)[1]['models'][0]
        self.assertEqual((item['correctness'], item['ctest']['status']), ('passed', 'passed'))
        item = self.run_shard('skipped', path)[1]['models'][0]
        self.assertEqual((item['correctness'], item['ctest']['status']), ('error', 'error'))
        # Other models have their suites as evidence.
        self.assertEqual(self.run_shard('skipped')[1]['models'][0]['correctness'], 'passed')

    def test_missing_results_never_pass(self):
        import devlab_merge
        plan = self.plan(self.QWEN27)
        plan['shards'] = devlab_plan.shard(plan)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for row in plan['shards']:
                ShardTest().write_shard(root / 'in', row)
            merged = devlab_merge.merge(plan, root / 'in', root / 'out')
        item = merged['models'][0]
        self.assertEqual((item['correctness'], item['ctest']['status']), ('error', 'error'))
        self.assertEqual(merged['status'], 'failed')


class TimingTest(unittest.TestCase):
    def test_service_arms_alternate_which_revision_goes_first(self):
        # Always running main first would bias every repeat the same way.
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'assets.json').write_text('{}')
            argv = ['service_phases.py', '--base-binary', '/base', '--head-binary', '/head',
                    '--assets', str(root / 'assets.json'), '--logs', str(root / 'logs'),
                    '--output', str(root / 'out.json'), '--model-id', 'qwen3-asr',
                    '--base-revision', 'a', '--head-revision', 'b', '--repeats', '4']
            with patch.object(sys, 'argv', argv), \
                    patch('service_phases.measure_arm', return_value={}), \
                    patch('service_phases.gpu_temperature', return_value=None), \
                    patch('service_phases.summarize', return_value=([], [])):
                service_phases.main()
            arms = json.loads((root / 'out.json').read_text())['arms']
        self.assertEqual([arm['revision'] for arm in arms],
                         ['base', 'head', 'head', 'base', 'base', 'head', 'head', 'base'])
        self.assertEqual([arm['repeat'] for arm in arms], [0, 0, 1, 1, 2, 2, 3, 3])

    def confirm(self, verdicts, patterns=None, checked=True):
        """Run repeat_paired with one phase whose verdict follows the repeats run."""
        arms = []
        def evaluate():
            return [{'key': 'long.prompt_ms', 'verdict': verdicts(len(arms) // 2), 'checked': checked}]
        with patch('builtins.print'):
            repeats, rounds = phases.repeat_paired(lambda repeat, side: arms.append((repeat, side)),
                                                   2, phases.MAX_REPEATS, evaluate, patterns)
        return repeats, rounds, arms

    def test_suspected_slowdown_confirms_with_balanced_pairs(self):
        # One stalled PR arm per pair must not fail a no-op change (#1385, #1389).
        repeats, rounds, arms = self.confirm(lambda done: 'slower' if done < 4 else 'noisy')
        self.assertEqual(repeats, 4)
        self.assertEqual(rounds, [{'after_repeats': 2, 'phases': ['long.prompt_ms']}])
        self.assertEqual([side for _, side in arms], ['base', 'head', 'head', 'base'] * 2)

    def test_persistent_slowdown_runs_every_confirmation_pair(self):
        repeats, rounds, arms = self.confirm(lambda done: 'slower')
        self.assertEqual(repeats, phases.MAX_REPEATS)
        self.assertEqual(len(arms), 2 * phases.MAX_REPEATS)
        self.assertEqual([round_['after_repeats'] for round_ in rounds], [2, 4])

    def test_ungated_or_unchecked_slowdown_needs_no_confirmation(self):
        self.assertEqual(self.confirm(lambda done: 'slower', patterns=['*.predicted_ms'])[:2], (2, []))
        self.assertEqual(self.confirm(lambda done: 'slower', patterns=[])[:2], (2, []))
        self.assertEqual(self.confirm(lambda done: 'slower', checked=False)[:2], (2, []))
        self.assertEqual(self.confirm(lambda done: 'faster')[:2], (2, []))

    def test_drafts_are_required_per_binary_not_per_arm(self):
        # A gated DSpark proposed no drafts for one prompt in one arm (PR #1747),
        # and for a whole arm whose first request stalled on streamed experts.
        def arm(*drafts, revision='head'):
            return {'revision': revision,
                    'requests': {label: {'completion_tokens': phases.GENERATED_TOKENS,
                                         'prompt_tokens': 10, 'draft_tokens': count}
                                 for (label, *_), count in zip(phases.REQUESTS, drafts)}}
        phases.check_workload([arm(4, 0, 5), arm(4, 3, 8)], 'dspark')
        phases.check_workload([arm(4, 3, 8, revision='base'), arm(0, 0, 0),
                               arm(4, 0, 5)], 'dspark')
        phases.check_workload([arm(0, 0, 0)], 'off')
        with self.assertRaisesRegex(ValueError, 'actual drafts'):
            phases.check_workload([arm(4, 3, 8, revision='base'), arm(0, 0, 0),
                                   arm(0, 0, 0)], 'mtp')
        short = arm(4, 3, 8)
        short['requests']['long']['completion_tokens'] -= 1
        with self.assertRaisesRegex(ValueError, 'token work'):
            phases.check_workload([short], 'mtp')

    def arms(self):
        return [{'revision': side, 'startup': {'init': 1, 'weights': 100,
                 'vision': None, 'structured': None, 'listen': 1},
                 'requests': {label: {'work': {'tokens': 10}, 'metrics': {'server_ms': value}}
                              for label in service_phases.REQUESTS}}
                for side, value in [('base', 100), ('head', 120), ('base', 100), ('head', 120)]]

    def test_generic_phase_server_does_not_require_flash_weights(self):
        server = phases.Server(Path('/gufo'), None, Path('/log'),
                               ['/gufo', 'serve', 'asr', '--model', '/asr'])
        self.assertEqual(server.command[:5], ['/gufo', 'serve', 'asr', '--model', '/asr'])
        self.assertIn('--port', server.command)
        self.assertNotIn('--mtp-model', server.command)

    def test_startup_uses_server_timestamps_and_ignores_loading_listener(self):
        server = phases.Server(Path('/gufo'), None, Path('/log'), ['/gufo'])
        server.spawned, server.ready = 10, 12
        server.events = [
            (10.1, '[server] event=listening monotonic_us=1000000'),
            (10.2, '[loader] event=load_started'),
            (11.1, '[loader] event=load_completed elapsed_ms=900 monotonic_us=2000000'),
            # Reader delivery and the health probe are deliberately much later.
            (11.5, '[server] event=listening monotonic_us=2001250'),
        ]
        measured = server.startup()
        self.assertEqual(measured['listen'], 1.25)
        self.assertEqual(measured['listen_source'], 'server')
        server.events = [(stamp, line.split(' monotonic_us=')[0]) for stamp, line in server.events]
        self.assertAlmostEqual(server.startup()['listen'], 900)
        self.assertEqual(server.startup()['listen_source'], 'health_poll')
        found, _ = service_phases.summarize(self.arms())
        listen = next(phase for phase in found if phase['key'] == 'startup.listen')
        self.assertFalse(listen['checked'])
        arms = self.arms()
        for arm in arms:
            arm['startup']['listen_source'] = 'server'
        found, _ = service_phases.summarize(arms)
        self.assertTrue(next(phase for phase in found if phase['key'] == 'startup.listen')['checked'])

    def test_server_work_must_match_and_repeats_must_be_complete(self):
        arms = self.arms()
        phases, diverged = service_phases.summarize(arms)
        self.assertFalse(diverged)
        self.assertEqual([p['key'] for p in phases if p['group'] == 'startup'],
                         ['startup.init', 'startup.weights', 'startup.vision', 'startup.structured', 'startup.listen'])
        self.assertEqual(next(p for p in phases if p['key'] == 'short.server_ms')['verdict'], 'slower')
        arms[1]['requests']['short']['work']['tokens'] = 11
        phases, diverged = service_phases.summarize(arms)
        self.assertEqual(diverged, ['short'])
        self.assertEqual(next(p for p in phases if p['key'] == 'short.server_ms')['verdict'], 'noisy')
        with self.assertRaises(ValueError):
            service_phases.summarize(arms[:-1])
        for value in ('nan', '-1', 'inf'):
            with self.assertRaises(ValueError):
                service_phases.number(value, 'duration_ms')

    def test_websocket_events_are_timed_from_their_send(self):
        # ASR and TTS WebSocket rows (#1507): cumulative milestones, not every event.
        delta = service_phases.ASR_DELTA
        events = [{'time': 9.0, 'sent': 'input_audio_buffer.commit'},
                  {'time': 10.0, 'type': 'input_audio_buffer.committed', 'event': {}},
                  {'time': 10.25, 'type': delta, 'event': {}}, {'time': 10.5, 'type': delta, 'event': {}},
                  {'time': 11.0, 'type': service_phases.ASR_COMPLETED, 'event': {}}]
        self.assertEqual(service_phases.websocket_metrics(events, 10.0),
                         {'first_delta_ms': 250, 'completed_ms': 1000})
        events = [{'time': 1.0, 'sent': 'input.text'},
                  {'time': 1.5, 'type': 'audio.start', 'event': {'sentence_index': 0}},
                  {'time': 2.0, 'type': 'audio', 'bytes': 2}, {'time': 2.5, 'type': 'audio', 'bytes': 2},
                  {'time': 3.0, 'type': 'audio.done', 'event': {'sentence_index': 0}},
                  {'time': 3.5, 'type': 'audio.start', 'event': {'sentence_index': 1}},
                  {'time': 4.0, 'type': 'audio', 'bytes': 2},
                  {'time': 4.5, 'type': 'audio.done', 'event': {'sentence_index': 1}},
                  {'time': 5.0, 'type': 'session.done', 'event': {'total_sentences': 2}}]
        self.assertEqual(service_phases.websocket_metrics(events, 1.0), {
            'first_audio_0_ms': 1000, 'first_audio_1_ms': 3000, 'session_done_ms': 4000})

    def test_websocket_row_with_different_work_is_inconclusive(self):
        arms = self.arms()
        for arm, deltas in zip(arms, (2, 2, 2, 3)):
            arm['requests']['websocket'] = {'work': {'deltas': deltas},
                                            'metrics': {'first_delta_ms': 10.0, 'completed_ms': 100.0}}
        phases, diverged = service_phases.summarize(arms)
        self.assertIn('websocket', diverged)
        rows = {p['key']: p for p in phases if p['group'] == 'websocket'}
        self.assertEqual(set(rows), {'websocket.first_delta_ms', 'websocket.completed_ms'})
        self.assertEqual({p['verdict'] for p in rows.values()}, {'noisy'})
        # A metric only the first head arm has gets no base to compare.
        arms[1]['requests']['websocket']['metrics']['first_audio_2_ms'] = 30.0
        arms[1]['requests']['websocket']['work']['deltas'] = 3
        phases, _ = service_phases.summarize(arms)
        extra = next(p for p in phases if p['key'] == 'websocket.first_audio_2_ms')
        self.assertEqual((extra['base'], extra['head'], extra['verdict']), ([None, None], [30.0, None], 'noisy'))

    def test_npu_fallback_fails_the_timing_arm(self):
        with tempfile.TemporaryDirectory() as directory:
            log = Path(directory) / 'server.log'
            log.write_text('[INFO] npu: qwen3dec ready\n')
            self.assertEqual(service_phases.npu_fallbacks(log), [])
            log.write_text('[WARN] npu: qwen3dec unavailable (busy); decoding on the CPU\n')
            self.assertEqual(len(service_phases.npu_fallbacks(log)), 1)

    def test_base_without_npu_yields_pr_only_observations(self):
        reason = 'base binary has no --npu; PR-only NPU timings'
        arms = [arm if arm['revision'] == 'head' else {'revision': 'base', 'unsupported': reason}
                for arm in self.arms()]
        found, diverged = service_phases.summarize(arms)
        self.assertFalse(diverged)
        self.assertTrue(found)
        for phase in found:
            self.assertEqual(phase['base'], [None, None])
            self.assertEqual((phase['verdict'], phase['checked'], phase['advisory_reason']),
                             ('missing', False, reason))
        short = next(phase for phase in found if phase['key'] == 'short.server_ms')
        self.assertEqual(short['head'], [120, 120])
        plan = devlab_plan.select(['src/platform/npu/host_ops.cpp'], devlab_models.registry())
        plan.update(base='a'*40, head='b'*40, models=[m for m in plan['models'] if m['id'] == 'qwen3-asr-npu'],
                    groups=[g for g in plan['groups'] if g['profile'].startswith('qwen3-asr-npu')])
        row = {**plan['groups'][0], 'status': 'passed'}
        summary = {'groups': [row], 'models': [{'id': 'qwen3-asr-npu', 'correctness': 'passed', 'timing': 'passed'}]}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data = {'revisions': {'base': plan['base'], 'head': plan['head']}, 'arms': arms, 'phases': found,
                    'diverged': diverged, 'settings': {'repeats': 2, 'slowdown': .05, 'noise_ms': 10,
                    'requests': service_phases.REQUESTS}, 'wall_s': 1}
            (root/'qwen3-asr-npu.phases.json').write_text(json.dumps(data))
            args = type('Args', (), {'authorize': 'success', 'smoke': 'success', 'benchmark': False,
                                    'results': root, 'run_url': 'https://run'})()
            self.assertEqual(report.timing_state(data), 'observations')
            state, description, comment = report.render_models(args, plan, summary)
            self.assertEqual(state, 'success')
            self.assertIn('timing observations retained', description)
            self.assertIn(reason, comment)
            self.assertIn('— → 120 ms', comment)

    def test_report_does_not_pass_missing_models_or_speed(self):
        plan = devlab_plan.select(['src/serving/api/router/src/transcription.rs'], without_npu(devlab_models.registry()))
        plan.update(base='a'*40, head='b'*40)
        row = {**plan['groups'][0], 'status': 'passed'}
        summary = {'groups': [row], 'models': [{'id': 'qwen3-asr', 'correctness': 'passed', 'timing': 'passed'}]}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            args = type('Args', (), {'authorize': 'success', 'smoke': 'success', 'benchmark': False,
                                    'results': root, 'run_url': 'https://run'})()
            state, description, comment = report.render_models(args, plan, summary)
            self.assertEqual(state, 'error')
            self.assertIn('incomplete', description)
            self.assertIn('Qwen3-ASR', comment)
            phases, diverged = service_phases.summarize(self.arms())
            data = {'revisions': {'base': plan['base'], 'head': plan['head']}, 'arms': self.arms(), 'phases': phases, 'diverged': diverged,
                    'settings': {'repeats': 2, 'slowdown': .05, 'noise_ms': 10, 'requests': service_phases.REQUESTS},
                    'wall_s': 1}
            (root/'qwen3-asr.phases.json').write_text(json.dumps(data))
            state, _, comment = report.render_models(args, plan, summary)
            self.assertEqual(state, 'failure')
            self.assertIn('Every repeat', comment)
            for phase in data['phases']:
                if phase['verdict'] == 'slower':
                    phase['verdict'] = 'same'
            (root/'qwen3-asr.phases.json').write_text(json.dumps(data))
            self.assertEqual(report.render_models(args, plan, summary)[0], 'success')
            checked = next(phase for phase in data['phases'] if phase['key'] == 'short.server_ms')
            checked['verdict'] = 'noisy'
            (root/'qwen3-asr.phases.json').write_text(json.dumps(data))
            state, description, comment = report.render_models(args, plan, summary)
            self.assertEqual(state, 'success')
            self.assertIn('timing warning', description)
            self.assertIn('⚠️', comment)
            state, description, comment = report.render_models(args, {**plan, 'tier': 'full'}, summary)
            self.assertEqual(state, 'success')
            self.assertIn('timing warning', description)
            self.assertIn('⚠️', comment)
            checked['comparable_work'] = False
            (root/'qwen3-asr.phases.json').write_text(json.dumps(data))
            self.assertEqual(report.render_models(args, plan, summary)[0], 'error')
            checked['comparable_work'] = True
            checked['verdict'] = 'missing'
            (root/'qwen3-asr.phases.json').write_text(json.dumps(data))
            self.assertEqual(report.render_models(args, plan, summary)[0], 'error')
            self.assertEqual(report.render_models(args, plan, {'groups': [], 'models': []})[0], 'error')


class WindowsPortabilityTest(unittest.TestCase):
    """The harness pieces that differ on the Windows Devlab runners, mocked on any host."""

    def test_servers_stop_with_ctrl_break_on_windows_and_sigint_elsewhere(self):
        process = SimpleNamespace(send_signal=unittest.mock.Mock())
        with patch.object(run_module.os, 'name', 'nt'), \
                patch.object(run_module.signal, 'CTRL_BREAK_EVENT', 1, create=True):
            run_module.interrupt_server(process)
        process.send_signal.assert_called_once_with(1)
        process.send_signal.reset_mock()
        with patch.object(run_module.os, 'name', 'posix'):
            run_module.interrupt_server(process)
        process.send_signal.assert_called_once_with(run_module.signal.SIGINT)

    def test_phase_server_uses_the_portable_start_and_stop(self):
        with tempfile.TemporaryDirectory() as directory:
            server = phases.Server(Path('/gufo'), None, Path(directory) / 'server.log', ['/gufo'])
            process = SimpleNamespace(stdout=iter(()), returncode=None, poll=lambda: None,
                                      wait=unittest.mock.Mock(), kill=unittest.mock.Mock())
            with patch.object(phases, 'SERVER_POPEN', {'creationflags': 512}), \
                    patch.object(phases.subprocess, 'Popen', return_value=process) as popen, \
                    patch.object(phases, 'interrupt_server') as interrupt, \
                    patch.object(phases.time, 'perf_counter', side_effect=[0, 0, 10]):
                with self.assertRaises(TimeoutError):
                    server.start(1)
                server.stop()
            self.assertEqual(popen.call_args.kwargs['creationflags'], 512)
            self.assertEqual(popen.call_args.kwargs['encoding'], 'utf-8')
            interrupt.assert_called_once_with(process)

    def test_windows_temperature_reads_the_hottest_acpi_thermal_zone(self):
        def reading(stdout, returncode=0):
            return SimpleNamespace(stdout=stdout, returncode=returncode)

        with patch.object(phases.os, 'name', 'nt'), patch.object(phases.subprocess, 'run') as probe:
            probe.return_value = reading('3132 313\r\n0 320\r\n\r\n')
            self.assertEqual(phases.gpu_temperature(), 46.9)
            self.assertEqual(probe.call_args.args[0][0], 'powershell')
            probe.return_value = reading(' \r\n0 0\r\n')
            self.assertIsNone(phases.gpu_temperature())
            probe.return_value = reading('3132 313\n', returncode=1)
            self.assertIsNone(phases.gpu_temperature())
            probe.side_effect = FileNotFoundError('powershell')
            self.assertIsNone(phases.gpu_temperature())

    def test_cache_budget_reads_windows_available_physical_memory(self):
        import ctypes  # Before os.name is mocked: ctypes selects its platform on import.
        def status(pointer):
            pointer._obj.ullAvailPhys = available
            return 1

        kernel32 = SimpleNamespace(GlobalMemoryStatusEx=status)
        with patch.object(cache_rotation.os, 'name', 'nt'), \
                patch.object(ctypes, 'windll', SimpleNamespace(kernel32=kernel32), create=True):
            available = 96 << 30
            self.assertEqual(cache_rotation.host_available_memory(), 96 << 30)
            available = 0
            with self.assertRaises(ValueError):
                cache_rotation.host_available_memory()
        if Path('/proc/meminfo').is_file():
            self.assertGreater(cache_rotation.host_available_memory(), 0)


if __name__ == '__main__':
    unittest.main()
