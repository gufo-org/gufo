#!/usr/bin/env python3
"""Pinned Devlab model assets and production commands; downloads are plan-scoped."""

import argparse
import importlib.util
import json
from pathlib import Path, PurePosixPath
import re
import time
import traceback

HERE = Path(__file__).resolve().parent
REGISTRY = HERE / 'devlab.json'


def registry():
    data = json.loads(REGISTRY.read_text())
    assert data['schema'] == 1
    owners = set(data['models']) | set(data['representatives'])
    for rule in data['rules']:
        if not set(rule['owners']) <= owners:
            raise ValueError('Unknown owner in ' + rule['id'])
        # Such a rule runs only the owner's CTest groups that name it.
        for owner in rule['owners'] if rule.get('gpu_tests_only') else []:
            groups = data['models'].get(owner, {}).get('ctest', [])
            if not any(rule['id'] in group['rules'] for group in groups):
                raise ValueError(f"{rule['id']}: {owner} has no CTest group naming this gpu_tests_only rule")
    for key, reason in data.get('disabled', {}).items():
        if key not in data['models'] or not reason:
            raise ValueError('Disabled models need a known id and a reason: ' + key)
    for name, asset in data['assets'].items():
        if not re.fullmatch('[0-9a-f]{40}', asset['revision']):
            raise ValueError('Unpinned asset: ' + name)
        for path in asset['required']:
            if PurePosixPath(path).is_absolute() or '..' in PurePosixPath(path).parts:
                raise ValueError('Invalid asset path: ' + path)
    return data


def asset_keys(plan, data):
    keys = set()
    for selection in plan['models']:
        # GPU tests that name no model file run without the model's weights.
        if selection.get('gpu_tests_only') and not selection['ctest']['environment']:
            continue
        model = data['models'][selection['id']]
        keys.add(model['asset'])
        if 'draft_asset' in model:
            keys.add(model['draft_asset'])
        if 'checkpoint_asset' in model:
            keys.add(model['checkpoint_asset'])
        if 'vae_asset' in model:
            keys.add(model['vae_asset'])
        if model['category'] == 'tts':
            keys.add('asr')  # The main binary is the fixed intelligibility evaluator.
    return sorted(keys)


def allow_large_http_downloads():
    from huggingface_hub import constants
    # The runner's Hugging Face mirror and Xet settings are not visible in the job log.
    xet = importlib.util.find_spec('hf_xet') is not None and not constants.HF_HUB_DISABLE_XET
    route = f'Hub endpoint {constants.ENDPOINT}; Xet {"enabled" if xet else "disabled"}'
    print(route, flush=True)
    # Without Xet headers or hf_xet, files over 50 GB come over HTTP.
    constants.MAX_HTTP_DOWNLOAD_SIZE = 1 << 40
    return route


def download(plan, cache, data):
    from huggingface_hub import snapshot_download
    paths = {}
    for key in asset_keys(plan, data):
        asset = data['assets'][key]
        destination = cache / key / asset['revision']
        print('Download', key, asset['revision'], 'to', destination, flush=True)
        existing = sum((destination / name).is_file() for name in asset['required'])
        print(f'{key}: {existing}/{len(asset["required"])} required files already present', flush=True)
        started = time.perf_counter()
        for attempt in range(3):
            try:
                snapshot_download(repo_id=asset['repo'], revision=asset['revision'],
                                  allow_patterns=asset['patterns'], local_dir=destination)
                break
            except Exception as error:
                print(f'{key}: attempt {attempt + 1} failed: {error}', flush=True)
                if attempt == 2:
                    raise
                time.sleep(2)
        for name in asset['required']:
            path = destination / name
            if not path.is_file() or not path.stat().st_size:
                raise FileNotFoundError(path)
        paths[key] = str(destination.resolve())
        print(f'{key}: ready in {time.perf_counter() - started:.1f} s', flush=True)
    return paths


def llm_command(model_id, binary, assets, *, mode=None, context=32768, sessions=1):
    model = registry()['models'][model_id]
    if model['category'] != 'llm':
        raise ValueError('Not an LLM: ' + model_id)
    root = Path(assets[model['asset']])
    command = [str(binary), 'serve', 'llm', '--model', str(root / model['target']),
               '--speculative', mode or model['mode'], '--context', str(context),
               '--sessions', str(sessions), model['draft_option'],
               str(Path(assets[model['draft_asset']]) / model['draft'])]
    if model.get('projector'):
        command += ['--mmproj', str(root / model['projector'])]
    return command


def service_command(model_id, binary, assets, audio_root, public_model):
    model = registry()['models'][model_id]
    # `serve` names the server when it differs from the functional service (music).
    command = [str(binary), 'serve', model.get('serve', model['service']), '--model', str(assets[model['asset']]),
               '--served-model-name', public_model]
    if 'vae_asset' in model:
        command += ['--vae-model', str(assets[model['vae_asset']])]
    if model.get('variant') == 'base':
        command += ['--voice', f'narrator={audio_root / "clear-english-voice.wav"}',
                    '--voice-text', f'narrator={audio_root / "clear-english-voice.txt"}']
    if model.get('npu'):
        command += ['--npu']
    return command


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--cache', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--shard', help="Fetch only this shard's model assets")
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text())
    if args.shard:
        shard = next(row for row in plan['shards'] if row['id'] == args.shard)
        models = {part['model'] for part in shard['parts']}
        plan = {**plan, 'models': [row for row in plan['models'] if row['id'] in models]}
    route = allow_large_http_downloads()
    try:
        paths = download(plan, args.cache.resolve(), registry())
    except Exception:
        # The workflow shows only the log's tail; repeat the route after the traceback.
        traceback.print_exc()
        raise SystemExit('Download failed; ' + route)
    args.output.write_text(json.dumps(paths, indent=2) + '\n')


if __name__ == '__main__':
    main()
