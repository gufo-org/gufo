"""Seed inputs for each target, made from the repository's own fixtures and a
few small files written here. The first byte of an input picks the reader."""

import base64
import gzip
import io
import json
import re
import struct
import wave
import zlib


def form(fields):
    body = b''
    for name, filename, content in fields:
        extra = f'; filename="{filename}"' if filename else ''
        body += (f'--x\r\nContent-Disposition: form-data; name="{name}"{extra}\r\n\r\n'
                 ).encode() + content + b'\r\n'
    return body + b'--x--\r\n'


def requests(root):
    tool = {'name': 'f', 'description': 'd', 'parameters': {
        'type': 'object', 'properties': {'a': {'type': 'string'}}}}
    image = {'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,AAAA'}}
    call = {'id': 'c', 'type': 'function', 'function': {'name': 'f', 'arguments': '{"a":"b"}'}}
    chat = {
        'model': 'model', 'stream': True, 'stream_options': {'include_usage': True},
        'temperature': 0.5, 'top_p': 0.9, 'top_k': 4, 'seed': 1, 'stop': ['a', 'b'],
        'max_tokens': 8, 'logprobs': True, 'top_logprobs': 2, 'reasoning_effort': 'high',
        'tools': [{'type': 'function', 'function': tool | {'strict': True}}],
        'tool_choice': 'auto', 'parallel_tool_calls': True,
        'response_format': {'type': 'json_schema',
                            'json_schema': {'name': 'n', 'schema': tool['parameters']}},
        'messages': [
            {'role': 'system', 'content': 's'},
            {'role': 'user', 'content': [{'type': 'text', 'text': 'hi'}, image]},
            {'role': 'assistant', 'content': None, 'tool_calls': [call]},
            {'role': 'tool', 'tool_call_id': 'c', 'content': 'r'}]}
    responses = {
        'model': 'model', 'instructions': 'i', 'max_output_tokens': 8,
        'reasoning': {'effort': 'low'}, 'tools': [{'type': 'function', **tool}],
        'input': [
            {'type': 'message', 'role': 'user',
             'content': [{'type': 'input_text', 'text': 'hi'},
                         {'type': 'input_image', 'image_url': 'data:image/png;base64,AAAA'}]},
            {'type': 'function_call', 'call_id': 'c', 'name': 'f', 'arguments': '{}'},
            {'type': 'function_call_output', 'call_id': 'c', 'output': 'r'}]}
    messages = {
        'model': 'model', 'max_tokens': 8, 'system': [{'type': 'text', 'text': 's'}],
        'thinking': {'type': 'enabled', 'budget_tokens': 1024},
        'tools': [{'name': 'f', 'input_schema': tool['parameters']}],
        'messages': [
            {'role': 'user', 'content': [
                {'type': 'text', 'text': 'hi'},
                {'type': 'image', 'source': {'type': 'base64', 'media_type': 'image/png',
                                             'data': 'AAAA'}}]},
            {'role': 'assistant', 'content': [
                {'type': 'tool_use', 'id': 'c', 'name': 'f', 'input': {'a': 'b'}}]},
            {'role': 'user', 'content': [
                {'type': 'tool_result', 'tool_use_id': 'c', 'content': 'r'}]}]}
    completion = {'prompt': 'p', 'max_tokens': 4, 'n_predict': 4, 'stream': True,
                  'stop': ['a'], 'temperature': 1, 'lora': [{'id': 0, 'scale': 1}]}
    embedding = {'model': 'model', 'input': ['a', 'b'], 'encoding_format': 'base64',
                 'dimensions': 128}
    parts = {'input': [{'content': [{'type': 'text', 'text': 'a'},
                                    {'type': 'image_url', 'image_url': {'url': 'AAAA'}}]}]}
    video = {'model': 'model', 'prompt': 'p', 'size': '640x384', 'seconds': '2', 'seed': 1}
    image = {'model': 'model', 'prompt': 'p', 'size': '64x64', 'n': 1, 'seed': 1, 'steps': 2}
    speech = {'model': 'model', 'input': 'hi', 'voice': 'alloy', 'response_format': 'pcm',
              'stream_format': 'sse', 'instructions': 'i', 'seed': 1, 'temperature': 0.5}
    sdapi = {'prompt': 'p <lora:a:1>', 'negative_prompt': 'n', 'width': 64, 'height': 64,
             'steps': 2, 'cfg_scale': 1, 'init_images': ['AAAA'], 'denoising_strength': 0.5}
    bodies = [chat, responses, messages, completion, completion, {'content': 'p'},
              embedding, None, video, speech, image, None, sdapi, sdapi]
    for route, body in enumerate(bodies):
        if body is not None:
            yield route, json.dumps(body).encode()
    yield 6, json.dumps(parts).encode()
    text = [(name, None, str(value).encode()) for name, value in video.items()]
    yield 7, form([*text, ('input_reference', 'a.png', b'data')])
    text = [(name, None, str(value).encode()) for name, value in image.items()]
    yield 11, form([*text, ('image[]', 'a.png', b'data'), ('mask', 'm.png', b'data')])


def messages(root):
    session = {'type': 'session.update', 'session': {
        'type': 'realtime', 'model': 'model', 'instructions': 'i',
        'output_modalities': ['audio'], 'tools': [{'type': 'function', 'name': 'f'}],
        'audio': {'input': {'format': {'type': 'audio/pcm', 'rate': 24000},
                            'turn_detection': {'type': 'server_vad', 'threshold': 0.5}},
                  'output': {'voice': 'alloy'}}}}
    item = {'type': 'conversation.item.create', 'item': {
        'type': 'message', 'role': 'user', 'content': [{'type': 'input_text', 'text': 'hi'}]}}
    events = [session, item, {'type': 'input_audio_buffer.append', 'audio': 'AAAAAA=='},
              {'type': 'input_audio_buffer.commit'}, {'type': 'response.create'},
              {'type': 'response.cancel'}, {'type': 'input_audio_buffer.clear'},
              {'type': 'conversation.item.delete', 'item_id': 'a'}]
    for flags in (0, 12, 24):
        yield flags, '\n'.join(map(json.dumps, events)).encode()
    # Route 1 reads commands and 2 responses of request 1; 4 and 5 read those
    # outside a request.
    yield 1, tp_request()
    yield 1, tp_request(tp_constraint())
    yield 4, struct.pack('<QI', 0, 3)
    member = struct.Struct('<QIiIQiI')
    for operation, fields in {
            2: {'count': 1, 'prompt_size': 4, 'lookahead': 1, 'prompt_end': 4, 'plan': 1},
            3: {'token': 5}, 4: {'count': 2, 'rng': 7, 'pending': 5, 'drafts': 1},
            5: {'count': 1, 'digest': 9}, 9: {'prompt_size': 4}, 10: {}}.items():
        yield 1, tp_instruction(1, operation, **fields)
    for operation, fields in {
            1: {}, 11: {'batch': [member.pack(i, i, 5, 0, 0, -1, 0) for i in (1, 2)]}, 12: {},
            15: {'batch': [member.pack(i, i, 0, 2, 7, 5, 0) for i in (1, 2)], 'batch_drafts': 1},
            16: {'positions': [(0, 4), (1, 2)]}, 17: {'positions': [(0, 4)]},
            18: {'first': 1, 'end': 2}, 19: {'end': 2, 'key': 3},
            20: {'end': 2, 'key': 3, 'key_first': 1, 'private': 1}}.items():
        yield 4, tp_instruction(0, operation, **fields)
    yield 2, struct.pack('<QIQI', 1, 2, 3, 0)
    yield 2, struct.pack('<QIQI', 1, 2, 3, 1) + b'e'
    yield 2, struct.pack('<QIIQQIQ2iI', 1, 1, 2, 4, 3, 2, 64, 5, 6, 0)
    yield 5, struct.pack('<QIQI', 0, 2, 3, 0)


def tp_string(text):
    return struct.pack('<I', len(text)) + text


def tp_constraint():
    tool = b''.join(map(tp_string, (b'f', b'd', b'{"type":"object"}', b'{}')))
    return tp_string(b'{"type":"json_object"}') + struct.pack('<III', 2, 0, 1) + tool


def tp_request(constraint=b''):
    """Request 1 with three prompt tokens, a client and a prompt context."""
    flags = 1 | 4 | 8 if constraint else 0
    return (struct.pack('<QI6I3i', 1, 1, 8, 1, 2, 3, 1, 1, 5, 6, 7) + b'cx'
            + struct.pack('<fiffQqfQffII', 0.5, 4, 0.9, 0, 1, 1, 1, 64, 0, 0, 2, flags)
            + constraint + (struct.pack('<QI', 16, 1) if constraint else b''))


def tp_instruction(sequence, operation, positions=(), batch=(), **fields):
    def value(name, default=0):
        return fields.get(name, default)
    return (struct.pack(
        '<QIIQIiIIIQQiIIQQQQI', sequence, 2, operation, 1, 0, value('token'), value('offset'),
        value('count'), value('prompt_size'), value('digest'), value('rng'), value('pending', -1),
        0, value('private'), value('first'), value('end'), value('key'), value('key_first'),
        len(positions))
        + b''.join(struct.pack('<IQ', *position) for position in positions)
        + struct.pack('<6I', value('batch_drafts'), value('lookahead'), value('prompt_end'),
                      value('plan'), value('drafts'), len(batch)) + b''.join(batch))


def frame(opcode, payload, fin=True):
    mask = b'\1\2\3\4'
    if len(payload) < 126:
        size = bytes([0x80 | len(payload)])
    else:
        size = b'\xfe' + struct.pack('>H', len(payload))
    masked = bytes(byte ^ mask[i % 4] for i, byte in enumerate(payload))
    return bytes([(0x80 if fin else 0) | opcode]) + size + mask + masked


def http(root):
    yield 0, (b'POST /v1/chat/completions?model=a%20b HTTP/1.1\r\nHost: a\r\n'
              b'Content-Length: 2\r\nContent-Type: application/json\r\n'
              b'Expect: 100-continue\r\nConnection: keep-alive, upgrade\r\n\r\n{}')
    yield 0, b'POST / HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n'
    for path in sorted((root / 'tests/fixtures/multipart').glob('*.form')):
        data = path.read_bytes()
        boundary = data[2:data.index(b'\r\n')]
        yield 1, b'multipart/form-data; boundary=' + boundary + b'\n' + data
    yield 1, b'multipart/form-data; boundary="x"\n' + form([('a', None, b'1'), ('b', 'f', b'2')])
    yield 2, b'model=a%20b+c&seed=1'
    yield 2, b'keep-alive, Upgrade'
    yield 3, frame(1, b'{"type": "start"}') + frame(9, b'p') + frame(8, b'\x03\xe8bye')
    yield 3, frame(2, b'a' * 200, fin=False) + frame(0, b'b')


def png(color, depth, width, height, row):
    def chunk(kind, data):
        return (struct.pack('>I', len(data)) + kind + data
                + struct.pack('>I', zlib.crc32(kind + data)))
    palette = chunk(b'PLTE', bytes(range(48))) if color == 3 else b''
    return (b'\x89PNG\r\n\x1a\n'
            + chunk(b'IHDR', struct.pack('>IIBBBBB', width, height, depth, color, 0, 0, 0))
            + palette + chunk(b'IDAT', zlib.compress((b'\1' + row) * height)) + chunk(b'IEND', b''))


def media(root):
    images = [path.read_bytes() for path in sorted((root / 'tests/fixtures/jpeg').glob('*.jpg'))]
    for color, channels in ((0, 1), (2, 3), (3, 1), (4, 2), (6, 4)):
        images.append(png(color, 8, 5, 4, bytes(5 * channels)))
    images.append(png(0, 1, 9, 2, b'\xaa\x80'))
    images.append(png(2, 16, 2, 2, bytes(12)))
    images.append(base64.b64decode('UklGRiQAAABXRUJQVlA4IBgAAAAwAQCdASoBAAEAAwA0JaQAA3AA/vuUAAA='))
    for data in images:
        yield 0, data
        yield 1, data
    for channels, width in ((1, 1), (1, 2), (2, 2), (2, 3), (1, 4)):
        out = io.BytesIO()
        with wave.open(out, 'wb') as audio:
            audio.setnchannels(channels)
            audio.setsampwidth(width)
            audio.setframerate(8000)
            audio.writeframes(bytes(range(240)) * channels * width)
        yield 2, out.getvalue()
        yield 3, out.getvalue()
    for path in sorted((root / 'tests/fixtures/audio').iterdir()):
        if path.suffix != '.md' and path.stat().st_size <= 32768:
            yield 3, path.read_bytes()


def gguf():
    def text(value):
        return struct.pack('<Q', len(value)) + value
    metadata = [
        text(b'general.architecture') + struct.pack('<I', 8) + text(b'qwen'),
        text(b'general.alignment') + struct.pack('<II', 4, 32),
        text(b'a.f') + struct.pack('<If', 6, 0.5),
        text(b'tokenizer.ggml.tokens') + struct.pack('<IIQ', 9, 8, 2) + text(b'a') + text(b'b'),
        text(b'a.i') + struct.pack('<IIQii', 9, 5, 2, 1, 2)]
    tensors = (text(b'w') + struct.pack('<IQQIQ', 2, 4, 2, 0, 0)
               + text(b'v') + struct.pack('<IQIQ', 1, 32, 8, 32))
    head = b'GGUF' + struct.pack('<IQQ', 3, 2, len(metadata)) + b''.join(metadata) + tensors
    return head + bytes(-len(head) % 32) + bytes(96)


def safetensors():
    head = json.dumps({
        '__metadata__': {'format': 'pt'},
        'a': {'dtype': 'F32', 'shape': [2, 2], 'data_offsets': [0, 16]},
        'b': {'dtype': 'U8', 'shape': [3], 'data_offsets': [16, 19]}}).encode()
    return struct.pack('<Q', len(head)) + head + bytes(19)


def qwen_tokenizer(root):
    """The tokenizer.json of the tokenizer's own test."""
    test = root / 'src/models/qwen/tests/tokenization/tokenizer_test.cpp'
    return re.search(r'R"json\((.*?)\)json"', test.read_text(), re.S)[1].encode()


def files(root):
    yield 5, qwen_tokenizer(root)
    yield 0, gguf()
    yield 1, safetensors()
    yield 2, gzip.compress(b'a' * 1000 + bytes(range(256)), mtime=0)
    yield 2, gzip.compress(b'', mtime=0)
    tokenizer = {
        'version': '1.0', 'truncation': None, 'padding': None,
        'added_tokens': [{'id': 3, 'content': '<s>', 'single_word': False, 'lstrip': False,
                          'rstrip': False, 'normalized': False, 'special': True}],
        'normalizer': {'type': 'Replace', 'pattern': {'String': ' '}, 'content': '_'},
        'pre_tokenizer': {'type': 'Split', 'pattern': {'String': ' '},
                          'behavior': 'MergedWithPrevious', 'invert': False},
        'post_processor': None, 'decoder': None,
        'model': {'type': 'BPE', 'dropout': None, 'unk_token': '<s>', 'byte_fallback': True,
                  'ignore_merges': False, 'vocab': {'a': 0, 'b': 1, 'ab': 2},
                  'merges': [['a', 'b']]}}
    yield 3, json.dumps(tokenizer).encode()


def text(root):
    yield 0, b'{"a": [1, -0.5e-3, 12345678901234567890, true, null, "\\u00e9\\ud83d\\ude00"]}'
    yield 0, b'[[[{"a": {}}]]]'
    yield 1, b'aGVsbG8gd29ybGQ='
    yield 1, bytes(range(256))


def of(target, root):
    for index, (route, data) in enumerate(globals()[target](root)):
        yield index, bytes([route]) + data
