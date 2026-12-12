#!/usr/bin/env python3
"""Paired main/PR server timings for embedding, ASR, TTS and image workloads."""

import argparse
import base64
import hashlib
import io
import json
import math
from pathlib import Path
import re
import subprocess
import time
import wave

from devlab_models import HERE, registry, service_command
from phases import MAX_REPEATS, Server, cool_down, gpu_temperature, repeat_paired, verdict
from metrics import NOISE_MS, SLOWDOWN


REQUESTS = {'short': 'Short input', 'second': 'Second input', 'repeat': 'Warm replay'}
# Eight steps: Turbo accepts no other count, and it bounds the full checkpoint.
IMAGE_STEPS = 8
# The server loads image weights on the first request, not at startup.
# A second prompt at the same size adds no phase the warm replay lacks.
IMAGE_REQUESTS = {'short': 'First 512×512 image (loads weights)', 'repeat': 'Warm 512×512 replay'}
# Music jobs: a bounded plan, an 8 s song from that score, and its warm replay.
# Times come from the runner's job telemetry; the HTTP requests only queue and poll.
MUSIC_REQUESTS = {'plan': 'Plan-only score (at most 300 ABC tokens)',
                  'song': 'First 8 s song from that score', 'repeat': 'Warm replay of the song'}
# ASR and TTS also stream over WebSocket; milestones are timed from the send they answer.
WEBSOCKET = {'websocket': 'WebSocket events'}
TTS_VOICES = {'base': 'narrator', 'custom': 'ryan', 'design': 'voice-design'}
TTS_INSTRUCTIONS = 'A clear English voice speaking calmly and naturally.'
TTS_STREAM_TEXT = 'The little brown dog ran across the garden. Please bring a glass of water to the table.'
ASR_DELTA = 'conversation.item.input_audio_transcription.delta'
ASR_COMPLETED = 'conversation.item.input_audio_transcription.completed'


def completed_log(path, request_id, event='completed'):
    for line in path.read_text().splitlines():
        if f'request={request_id} ' in line and f'event={event} ' in line:
            return dict(re.findall(r'(\w+)=([^\s]+)', line))
    raise ValueError(f'Missing server {event} metrics: ' + request_id)


def number(value, name):
    result = float(value)
    if not math.isfinite(result) or result < 0:
        raise ValueError('Invalid server metric: ' + name)
    return result


def supports_npu(binary, service):
    """Whether this build serves the service on the NPU; main before #1216 does not."""
    result = subprocess.run([str(binary), 'serve', service, '--help'], capture_output=True,
                            text=True, timeout=60)
    return '--npu' in result.stdout + result.stderr


def npu_fallbacks(log_path):
    """Server lines reporting an NPU program that fell back to a slower path."""
    return [line for line in log_path.read_text().splitlines()
            if ' npu: ' in line and ' unavailable ' in line]


def websocket_metrics(events, reference):
    """Milliseconds from `reference` to an ASR transcript's first delta and completion, or
    to each TTS sentence's first audio frame and the session's end. Cumulative, so a
    per-token or per-frame cost still shows in the last phase; websocket.jsonl keeps
    every event."""
    metrics, sentence = {}, None
    for event in events:
        kind = event.get('type')
        if kind == ASR_DELTA:
            name = 'first_delta_ms'
        elif kind == ASR_COMPLETED:
            name = 'completed_ms'
        elif kind == 'audio.start':
            sentence = event['event']['sentence_index']
            continue
        elif kind == 'audio':
            name = f'first_audio_{sentence}_ms'
        elif kind == 'session.done':
            name = 'session_done_ms'
        else:
            continue
        metrics.setdefault(name, (event['time'] - reference) * 1000)
    return metrics


def pcm24k(wav_bytes):
    """Mono PCM16 at 24 kHz, the Realtime input rate, from a mono PCM16 WAV."""
    import numpy
    with wave.open(io.BytesIO(wav_bytes)) as audio:
        assert (audio.getnchannels(), audio.getsampwidth()) == (1, 2), 'mono PCM16 WAV'
        rate, data = audio.getframerate(), audio.readframes(audio.getnframes())
    samples = numpy.frombuffer(data, '<i2').astype(numpy.float64)
    times = numpy.arange(round(len(samples) * 24000 / rate)) * rate / 24000
    return numpy.round(numpy.interp(times, numpy.arange(len(samples)), samples)).astype('<i2').tobytes()


class Stream:
    """A WebSocket session whose frames are kept with their times."""

    def __init__(self, root, path):
        from service_http import WebSocket
        self.socket, self.events = WebSocket(root, path), []

    def send(self, message):
        sent = self.socket.send_text(json.dumps(message))
        self.events.append({'time': sent, 'sent': message['type']})
        return sent

    def receive(self):
        opcode, payload, received = self.socket.receive()
        if opcode == 1:
            event = json.loads(payload)
            assert event.get('type') != 'error', event
            self.events.append({'time': received, 'type': event['type'], 'event': event})
        else:
            assert opcode == 2, ('unexpected WebSocket frame', opcode, payload[:200])
            self.events.append({'time': received, 'type': 'audio', 'bytes': len(payload)})
        return self.events[-1], payload

    def save(self, path, reference):
        with path.open('w') as evidence:
            for event in self.events:
                evidence.write(json.dumps({'ms': (event['time'] - reference) * 1000,
                                           **{k: v for k, v in event.items() if k != 'time'}}) + '\n')


def websocket_row(model, root, audio_root, output):
    """Times the streamed events of one ASR transcription or TTS utterance."""
    from service_http import audio_check
    if model['category'] == 'asr':
        stream = Stream(root, '/v1/realtime?intent=transcription&model=phases')
        assert stream.receive()[0]['type'] == 'session.created'
        stream.send({'type': 'session.update', 'session': {'type': 'transcription', 'audio': {
            'input': {'transcription': {'language': 'English'}}}}})
        assert stream.receive()[0]['type'] == 'session.updated'
        pcm = pcm24k((audio_root / 'clear-english-voice.wav').read_bytes())
        for at in range(0, len(pcm), 4800):
            stream.send({'type': 'input_audio_buffer.append',
                         'audio': base64.b64encode(pcm[at:at + 4800]).decode()})
        reference = stream.send({'type': 'input_audio_buffer.commit'})
        replies = []
        while not replies or replies[-1]['type'] != ASR_COMPLETED:
            replies.append(stream.receive()[0])
        types = [event['type'] for event in replies]
        committed = types.index('input_audio_buffer.committed')
        assert types[committed:committed + 2] == ['input_audio_buffer.committed', 'conversation.item.created'], types
        deltas = [event for event in replies if event['type'] == ASR_DELTA]
        assert deltas and set(types[:committed]) <= {ASR_DELTA} and set(types[committed + 2:-1]) <= {ASR_DELTA}, types
        text = ''.join(event['event']['delta'] for event in deltas)
        assert text.strip() and text == replies[-1]['event']['transcript'], replies[-1]
        work = {'deltas': len(deltas), 'text_sha256': hashlib.sha256(text.encode()).hexdigest()}
    else:
        stream = Stream(root, '/v1/audio/speech/stream')
        config = {'type': 'session.config', 'model': 'phases', 'voice': TTS_VOICES[model['variant']],
                  'language': 'English', 'seed': 42, 'max_new_tokens': 180, 'response_format': 'pcm',
                  'stream_audio': True, 'split_granularity': 'sentence'}
        if model['variant'] == 'design':
            config['instructions'] = TTS_INSTRUCTIONS
        stream.send(config)
        # The first sentence is synthesized while input.text is handled.
        reference = stream.send({'type': 'input.text', 'text': TTS_STREAM_TEXT})
        stream.send({'type': 'input.done'})
        sentences, starts, rate = {}, [], None
        while True:
            event, payload = stream.receive()
            if event['type'] == 'session.done':
                break
            if event['type'] == 'audio.start':
                starts.append(event['event']['sentence_index'])
                rate = event['event']['sample_rate']
                sentences[starts[-1]] = []
            elif event['type'] == 'audio':
                sentences[starts[-1]].append(payload)
        assert starts == [0, 1] and event['event']['total_sentences'] == 2, (starts, event)
        pcm = [b''.join(sentences[index]) for index in starts]
        for audio in pcm:
            audio_check(audio, wav=False, rate=rate)
        # As in the HTTP rows, the work is the amount of audio, not its bits.
        work = {'frames': [len(sentences[index]) for index in starts],
                'samples': [len(audio) // 2 for audio in pcm]}
    stream.socket.close()
    stream.save(output / 'websocket.jsonl', reference)
    return {'metrics': websocket_metrics(stream.events, reference), 'work': work}


def music_job(evidence, url, label, body, timeout=600):
    """Submit a music job, poll it to completion and return the finished job."""
    status, data, _ = evidence.call(url + '/audio/music', label=label, json={'model': 'phases', **body})
    assert status == 202, (status, data[:1000])
    job_id = json.loads(data)['id']
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        job = evidence.json(f'{url}/audio/music/{job_id}', label=label + '-poll', method='GET')
        if job['status'] in ('completed', 'failed', 'cancelled'):
            assert job['status'] == 'completed', job
            return job_id, job
        time.sleep(.5)
    raise AssertionError(f'{label}: job {job_id} did not finish in {timeout} s')


def music_rows(evidence, url):
    from music_service import LYRICS, SECONDS, SEED, STYLE
    rows = {}
    plan_id, job = music_job(evidence, url, 'plan', {'prompt': STYLE, 'lyrics': LYRICS, 'plan_only': True,
                                                     'seed': SEED, 'gufo': {'abc_max_tokens': 300}})
    telemetry = job['gufo']['telemetry']
    rows['plan'] = {'metrics': {'server_ms': number(telemetry['total_ms'], 'total_ms'),
                                'plan_ms': number(telemetry['plan_ms'], 'plan_ms')},
                    'work': {'plan_tokens': telemetry['plan_tokens']}}
    status, score, _ = evidence.call(f'{url}/audio/music/{plan_id}/score', label='plan-score', method='GET')
    assert status == 200 and score.startswith(b'X:'), score[:200]
    # A kernel change may plan another score; the song's work then differs and is not compared.
    song = {'prompt': STYLE, 'lyrics': LYRICS, 'duration': SECONDS, 'seed': SEED,
            'score': score.decode(), 'score_format': 'abc'}
    for label in ('song', 'repeat'):
        _, job = music_job(evidence, url, label, song)
        telemetry = job['gufo']['telemetry']
        rows[label] = {'metrics': {'server_ms': number(telemetry['total_ms'], 'total_ms'),
                                   **{phase + '_ms': number(telemetry[phase + '_ms'], phase + '_ms')
                                      for phase in ('semantic', 'acoustic', 'decode')}},
                       'work': {'score_sha256': hashlib.sha256(score).hexdigest(),
                                **{key: telemetry[key] for key in ('prefix_tokens', 'semantic_tokens')}}}
    return rows


def measure_arm(model_id, binary, assets, output, audio_root):
    from service_http import Evidence, audio_check
    output.mkdir(parents=True, exist_ok=False)
    model = registry()['models'][model_id]
    report = {'status': 'running', 'model': model_id}
    evidence = Evidence(output, report)
    launch = service_command(model_id, binary, assets, audio_root, 'phases')
    if model['category'] == 'music':
        launch += ['--root', str(output / 'jobs')]  # not the working directory
    server = Server(binary, None, output / 'server.log', launch)
    rows = {}
    try:
        server.start(600)
        startup = server.startup()
        url = f'http://127.0.0.1:{server.port}/v1'
        if model['category'] == 'music':
            rows = music_rows(evidence, url)  # timed by the runner; no per-request log lines
        labels = () if model['category'] == 'music' else IMAGE_REQUESTS if model['category'] == 'image' else REQUESTS
        for label in labels:
            if model['category'] == 'embedding':
                text = 'The river flows past the garden.' if label != 'second' else ' '.join(['river stone garden'] * 100)
                payload = evidence.json(url + '/embeddings', label=label,
                                        json={'model': 'phases', 'input': [text]})
                vector = payload['data'][0]['embedding']
                assert len(vector) == 768 and all(math.isfinite(x) for x in vector)
                work = {'prompt_tokens': payload['usage']['prompt_tokens'], 'inputs': len(payload['data'])}
            elif model['category'] == 'asr':
                payload = evidence.json(url + '/audio/transcriptions', label=label,
                    data={'model': 'phases', 'language': 'English', 'max_tokens': '128'},
                    files={'file': ('speech.wav', (audio_root / 'clear-english-voice.wav').read_bytes(), 'audio/wav')})
                assert payload['text'].strip(), payload
                work = {'text_sha256': hashlib.sha256(payload['text'].encode()).hexdigest()}
            elif model['category'] == 'rerank':
                count = 4 if label != 'second' else 40
                documents = [f'Passage {i}: the river flows past the garden and the old stone mill.'
                             for i in range(count)]
                payload = evidence.json(url + '/rerank', label=label, json={
                    'model': 'phases', 'query': 'where does the river flow', 'documents': documents})
                assert len(payload['results']) == count, payload
                work = {}
            elif model['category'] == 'image':
                payload = evidence.json(url + '/images/generations', label=label, json={
                    'model': 'phases', 'prompt': 'A small red cottage beside a lake at sunset',
                    'size': '512x512', 'steps': IMAGE_STEPS, 'seed': 7})
                assert len(payload['data']) == 1 and payload['data'][0]['b64_json'], payload.keys()
                # Kernel changes may move pixels; the work is the size and step count.
                work = {}
            else:
                text = ('The little brown dog ran across the garden.' if label != 'second'
                        else 'Please bring a glass of water to the table.')
                body = {'model': 'phases', 'voice': TTS_VOICES[model['variant']], 'input': text,
                        'seed': 42, 'language': 'English', 'max_new_tokens': 180}
                if model['variant'] == 'design':
                    body['instructions'] = TTS_INSTRUCTIONS
                status, payload, _ = evidence.call(url + '/audio/speech', label=label, json=body)
                assert status == 200, payload[:1000]
                audio_check(payload)
                work = {}
            request = report['requests'][-1]
            rows[label] = {'request_id': request['headers']['x-request-id'],
                           'headers': request['headers'], 'work': work}
        if model['category'] in ('asr', 'tts'):
            rows['websocket'] = websocket_row(model, f'http://127.0.0.1:{server.port}',
                                              audio_root, output)
        report['status'] = 'passed'
    except BaseException:
        report['status'] = 'failed'
        raise
    finally:
        server.stop()
        evidence.save()
    if model.get('npu'):
        # Timings of a GPU fallback are not NPU timings.
        fallbacks = npu_fallbacks(output / 'server.log')
        if fallbacks:
            raise RuntimeError('NPU programs unavailable: ' + '; '.join(fallbacks))
    for label, row in rows.items():
        if 'metrics' in row:
            continue  # timed by the client; no server log line
        log = completed_log(output / 'server.log', row['request_id'])
        row['metrics'] = {'server_ms': number(log['duration_ms'], 'duration_ms')}
        category = model['category']
        if category == 'asr':
            timing = dict(re.findall(r'([\w_]+);dur=([0-9.]+)', row['headers'].get('server-timing', '')))
            for phase in ('decode_audio', 'features', 'audio_encoder', 'text_decoder'):
                row['metrics'][phase + '_ms'] = number(timing[phase], phase)
            for key in ('audio_tokens', 'generated_tokens', 'chunks', 'audio_ms'):
                row['work'][key] = number(log[key], key)
        elif category == 'tts':
            row['metrics']['synthesis_ms'] = number(log['synthesis_ms'], 'synthesis_ms')
            for key in ('codec_steps', 'audio_ms'):
                row['work'][key] = number(log[key], key)
        elif category == 'image':
            generated = completed_log(output / 'server.log', row['request_id'], 'generated')
            for phase in ('prompt', 'denoise', 'vae'):
                row['metrics'][phase + '_ms'] = number(generated[phase + '_ms'], phase + '_ms')
            row['work'].update(size=generated['size'], steps=number(generated['steps'], 'steps'))
        elif category == 'rerank':
            for key in ('documents', 'prompt_tokens'):
                row['work'][key] = number(log[key], key)
        else:
            for key in ('prompt_tokens', 'inputs', 'dimensions'):
                row['work'][key] = number(log[key], key)
        del row['headers']
    return {'startup': startup, 'requests': rows}


def head_only(phase, reason):
    """PR timings without a base to compare: observations, never a verdict."""
    phase.update(verdict='missing', checked=False, advisory_reason=reason)
    return phase


def summarize(arms):
    by = {side: [arm for arm in arms if arm['revision'] == side] for side in ('base', 'head')}
    if len(by['base']) != len(by['head']) or len(by['base']) < 2:
        raise ValueError('Missing paired repeats')
    # A base without the feature under test has no comparable arm.
    unsupported = next((arm['unsupported'] for arm in by['base'] if arm.get('unsupported')), None)

    def value(arm, read):
        return None if arm.get('unsupported') else read(arm)

    phases, diverged = [], []
    for label in by['head'][0]['requests']:
        comparable = unsupported is None and all(
            base['requests'][label]['work'] == head['requests'][label]['work']
            for base, head in zip(by['base'], by['head']))
        if not comparable and unsupported is None:
            diverged.append(label)
        for metric in by['head'][0]['requests'][label]['metrics']:
            # Arms whose work differs may lack a metric.
            values = {side: [value(arm, lambda arm: arm['requests'][label]['metrics'].get(metric))
                             for arm in by[side]] for side in by}
            phase = {'group': label, 'key': label + '.' + metric, 'label': metric, **values}
            if unsupported:
                phases.append(head_only(phase, unsupported))
                continue
            phases.append({**phase, 'verdict': verdict(list(zip(values['base'], values['head'])))
                           if comparable else 'noisy', 'comparable_work': comparable})
    startup = []
    for metric in ('init', 'weights', 'vision', 'structured', 'listen'):
        values = {side: [value(arm, lambda arm: arm['startup'][metric]) for arm in by[side]]
                  for side in by}
        if unsupported:
            startup.append(head_only({'group': 'startup', 'key': 'startup.' + metric,
                                      'label': metric, **values}, unsupported))
            continue
        pairs = list(zip(values['base'], values['head']))
        startup.append({'group': 'startup', 'key': 'startup.' + metric, 'label': metric,
                         **values, 'verdict': verdict(pairs) if all(a is not None and b is not None
                                                                for a, b in pairs) else 'missing'})
    for phase in startup:
        if phase['key'] == 'startup.listen' and not unsupported:
            phase['checked'] = all(arm['startup'].get('listen_source') == 'server' for arm in arms)
            if not phase['checked']:
                phase['advisory_reason'] = 'server readiness timestamps unavailable'
    return startup + phases, diverged


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ('base-binary', 'head-binary', 'assets', 'logs', 'output'):
        parser.add_argument('--' + option, type=Path, required=True)
    for option in ('model-id', 'base-revision', 'head-revision'):
        parser.add_argument('--' + option, required=True)
    parser.add_argument('--audio-root', type=Path, default=HERE / 'fixtures/audio')
    parser.add_argument('--repeats', type=int, default=2)
    parser.add_argument('--max-repeats', type=int, default=MAX_REPEATS,
                        help='repeats a suspected slowdown may extend to')
    parser.add_argument('--timing-checks', type=json.loads,
                        help='JSON list of gated phase patterns; default: every phase')
    args = parser.parse_args()
    if args.repeats < 2:
        parser.error('at least two paired repeats are required')
    if args.max_repeats < args.repeats:
        parser.error('--max-repeats must be at least --repeats')
    assets = json.loads(args.assets.read_text())
    args.logs.mkdir(parents=True, exist_ok=False)
    model = registry()['models'][args.model_id]
    # Before main gains --npu, the PR's NPU timings have no base to compare with.
    unsupported = None
    if model.get('npu') and not supports_npu(args.base_binary, model['service']):
        unsupported = 'base binary has no --npu; PR-only NPU timings'
    arms = []
    started = time.perf_counter()
    idle = gpu_temperature()
    # Same thermal control as Flash-Next, with every reading retained.
    if idle is not None:
        time.sleep(30)
        idle = gpu_temperature()

    def measure(repeat, side):
        if side == 'base' and unsupported:
            arms.append({'revision': side, 'repeat': repeat, 'unsupported': unsupported})
            return
        temperature = cool_down(idle + 3) if idle is not None else None
        arm = measure_arm(args.model_id, getattr(args, side + '_binary').resolve(), assets,
                          args.logs / f'{side}-{repeat}', args.audio_root.resolve())
        arms.append({'revision': side, 'repeat': repeat, 'gpu_temp_c': temperature, **arm})
        # Retain completed arms even if a later arm fails.
        args.output.write_text(json.dumps({'status': 'incomplete', 'arms': arms}, indent=2) + '\n')

    # Alternating pairs, extended while a gated phase looks slower, as phases.py does.
    repeats, confirmations = repeat_paired(measure, args.repeats, args.max_repeats,
                                           lambda: summarize(arms)[0], args.timing_checks)
    phases, diverged = summarize(arms)
    category = registry()['models'][args.model_id]['category']
    requests = (IMAGE_REQUESTS if category == 'image' else MUSIC_REQUESTS if category == 'music'
                else {**REQUESTS, **WEBSOCKET} if category in ('asr', 'tts') else REQUESTS)
    result = {'schema': 1, 'status': 'passed', 'model': args.model_id,
              'revisions': {'base': args.base_revision, 'head': args.head_revision},
              'settings': {'repeats': repeats, 'initial_repeats': args.repeats,
                           'max_repeats': args.max_repeats, 'slowdown': SLOWDOWN, 'noise_ms': NOISE_MS,
                           'requests': requests, 'idle_temp_c': idle},
              'wall_s': time.perf_counter() - started, 'arms': arms,
              'phases': phases, 'diverged': diverged, 'confirmations': confirmations}
    args.output.write_text(json.dumps(result, indent=2) + '\n')


if __name__ == '__main__':
    main()
