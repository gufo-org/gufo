"""Coverage refusal checks for audio correctness and terminal streaming events."""

import base64
import hashlib
import math
from pathlib import Path
import socket
import struct
import tempfile
import threading
import unittest

import httpx

from service_http import (Evidence, WebSocket, events, audio_check, pcm_wav, speech_events,
                          transcript_events, websocket_accept, word_error_rate)


class ServiceContracts(unittest.TestCase):
    def test_word_error_rate_counts_insertions_deletions_and_unicode(self):
        self.assertEqual(word_error_rate('HELLO, world!', 'hello world'), 0)
        self.assertEqual(word_error_rate('è una prova', 'È una prova.'), 0)
        self.assertEqual(word_error_rate('one extra two', 'one two'), .5)
        self.assertEqual(word_error_rate('one', 'one two'), .5)
        self.assertEqual(word_error_rate('', 'one two'), 1)
        with self.assertRaises(ValueError):
            word_error_rate('one', '')

    def test_streams_require_completion_and_matching_payload(self):
        delta = {'type': 'transcript.text.delta', 'delta': 'hello'}
        done = {'type': 'transcript.text.done', 'text': 'hello'}
        self.assertEqual(transcript_events([delta, done]), 'hello')
        for items in ([], [delta], [delta, {**done, 'text': 'other'}], [done, done]):
            with self.assertRaises(AssertionError):
                transcript_events(items)
        audio = {'type': 'speech.audio.delta', 'audio': base64.b64encode(b'pcm').decode()}
        end = {'type': 'speech.audio.done'}
        self.assertEqual(speech_events([audio, end]), b'pcm')
        for items in ([], [audio], [end], [end, end]):
            with self.assertRaises(AssertionError):
                speech_events(items)

    def test_malformed_stream_retains_wire_evidence(self):
        wire = 'event: speech.audio.delta\ndata: {broken json}\n\n'
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'partial.sse'
            with self.assertRaises(ValueError):
                list(events(httpx.Response(200, text=wire), path=path))
            self.assertEqual(path.read_text(), wire)
        wire = 'event: transcript.text.delta\ndata: {"type":"other"}\n\n'
        with self.assertRaises(AssertionError):
            list(events(httpx.Response(200, text=wire)))

    def test_failed_case_is_retained(self):
        import json
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            evidence = Evidence(root, {'status': 'running'})
            with self.assertRaisesRegex(AssertionError, 'incorrect transcript'):
                with evidence.case('quality'):
                    raise AssertionError('incorrect transcript')
            report = json.loads((root / 'report.json').read_text())
            self.assertEqual(report['cases'][0]['status'], 'failed')
            self.assertIn('incorrect transcript', report['cases'][0]['error'])

    def test_audio_rejects_silence_truncation_and_partial_samples(self):
        for data in (b'', bytes(24000), b'x'):
            with self.assertRaises(AssertionError):
                audio_check(data, wav=False, rate=24000)
        pcm = b'\x00\x10' * 24000
        decoded, metrics = audio_check(pcm_wav(pcm, 24000))
        self.assertEqual(decoded, pcm)
        self.assertEqual(metrics['duration_seconds'], 1)
        self.assertTrue(math.isfinite(metrics['rms']))
        with self.assertRaises(AssertionError):
            audio_check(pcm_wav(pcm, 24000)[:-2])

    def test_audio_takes_the_sample_rate_from_the_wav(self):
        pcm = b'\x00\x10' * 48000
        decoded, metrics = audio_check(pcm_wav(pcm, 48000))
        self.assertEqual((decoded, metrics['sample_rate'], metrics['duration_seconds']), (pcm, 48000, 1))
        # Raw PCM has the rate of the WAV output, which the caller passes on.
        self.assertEqual(audio_check(pcm, wav=False, rate=48000)[1]['duration_seconds'], 1)
        with self.assertRaises(ValueError):
            audio_check(pcm, wav=False)
        # A WAV whose rate differs from the earlier output, or that no runner
        # may declare, fails.
        for wav, rate in ((pcm_wav(pcm, 48000), 24000), (pcm_wav(pcm, 384000), None)):
            with self.assertRaises(AssertionError):
                audio_check(wav, rate=rate)


def fake_websocket(script):
    """A one-connection server that upgrades with an independently computed
    accept and runs `script(connection, read_frame)`."""
    listener = socket.create_server(('127.0.0.1', 0))
    result = {}

    def serve():
        connection, _ = listener.accept()
        with connection, listener:
            request = b''
            while b'\r\n\r\n' not in request:
                request += connection.recv(4096)
            key = next(line.split(':', 1)[1].strip() for line in request.decode().split('\r\n')
                       if line.lower().startswith('sec-websocket-key:'))
            accept = base64.b64encode(hashlib.sha1(
                (key + '258EAFA5-E914-47DA-95CA-C5AB0DC85B11').encode()).digest()).decode()
            connection.sendall(('HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\n'
                                f'Connection: Upgrade\r\nSec-WebSocket-Accept: {accept}\r\n\r\n').encode())

            def read_frame():
                def take(size):
                    data = b''
                    while len(data) < size:
                        chunk = connection.recv(size - len(data))
                        if not chunk:
                            raise ConnectionError('client closed mid-frame')
                        data += chunk
                    return data
                first, second = take(2)
                size = second & 0x7F
                if size == 126:
                    size = struct.unpack('>H', take(2))[0]
                elif size == 127:
                    size = struct.unpack('>Q', take(8))[0]
                mask = take(4) if second & 0x80 else b''
                payload = take(size)
                if mask:
                    payload = bytes(byte ^ mask[i % 4] for i, byte in enumerate(payload))
                return first, bool(second & 0x80), payload
            result.update(script(connection, read_frame) or {})

    thread = threading.Thread(target=serve, daemon=True)
    thread.start()
    return f'http://127.0.0.1:{listener.getsockname()[1]}', thread, result


def server_frame(opcode, payload, final=True):
    size = len(payload)
    length = (bytes([size]) if size < 126 else bytes([126]) + struct.pack('>H', size)
              if size < 65536 else bytes([127]) + struct.pack('>Q', size))
    return bytes([(0x80 if final else 0) | opcode]) + length + payload


class WebSocketClient(unittest.TestCase):
    def test_accept_matches_the_rfc_sample(self):
        self.assertEqual(websocket_accept('dGhlIHNhbXBsZSBub25jZQ=='), 's3pPLMBiTxaQ9kYGzzhZRbK+xOo=')

    def test_frames_lengths_fragments_and_close(self):
        long = bytes(range(256)) * 274  # 70,144 bytes: a 64-bit length

        def script(connection, read_frame):
            first, masked, text = read_frame()
            connection.sendall(server_frame(1, b'hello') + server_frame(2, b'x' * 300)
                               + server_frame(2, long) + server_frame(1, b'frag', final=False)
                               + server_frame(9, b'p') + server_frame(0, b'mented'))
            pong = read_frame()
            close = read_frame()
            connection.sendall(server_frame(8, struct.pack('>H', 1000)))
            return {'first': first, 'masked': masked, 'text': text, 'pong': pong, 'close': close}

        url, thread, seen = fake_websocket(script)
        client = WebSocket(url, '/stream', timeout=10, key='dGhlIHNhbXBsZSBub25jZQ==')
        self.assertIsInstance(client.send_text('héllo'), float)
        self.assertEqual(client.receive()[:2], (1, b'hello'))
        self.assertEqual(client.receive()[:2], (2, b'x' * 300))
        self.assertEqual(client.receive()[:2], (2, long))
        self.assertEqual(client.receive()[:2], (1, b'fragmented'))
        self.assertEqual(client.close(), 1000)
        thread.join(10)
        self.assertEqual((seen['first'], seen['masked'], seen['text']), (0x81, True, 'héllo'.encode()))
        self.assertEqual(seen['pong'], (0x8A, True, b'p'))
        self.assertEqual(seen['close'], (0x88, True, struct.pack('>H', 1000)))

    def test_wrong_accept_is_refused(self):
        listener = socket.create_server(('127.0.0.1', 0))

        def serve():
            connection, _ = listener.accept()
            with connection, listener:
                connection.recv(4096)
                connection.sendall(b'HTTP/1.1 101 Switching Protocols\r\nSec-WebSocket-Accept: x\r\n\r\n')

        thread = threading.Thread(target=serve, daemon=True)
        thread.start()
        with self.assertRaises(AssertionError):
            WebSocket(f'http://127.0.0.1:{listener.getsockname()[1]}', '/stream', timeout=10)
        thread.join(10)


if __name__ == '__main__':
    unittest.main()
