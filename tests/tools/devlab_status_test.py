#!/usr/bin/env python3
"""The functional run's GitHub API calls: what they send, and which failures end the run."""

from contextlib import redirect_stderr, redirect_stdout
from email.message import Message
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
from urllib.error import HTTPError, URLError

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'tools/ci'))
import devlab_artifact  # noqa: E402
import devlab_status  # noqa: E402

SHA = 'a' * 40
LIMITED = dict(code=403, body=b'{"message": "API rate limit exceeded for installation."}')


def headers(**values):
    message = Message()
    for key, value in values.items():
        message[key.replace('_', '-')] = value
    return message


def error(code, body=b'', **values):
    return HTTPError('https://api.github.com/x', code, 'failed', headers(**values), io.BytesIO(body))


class Answer(io.BytesIO):
    def __init__(self, value, **values):
        super().__init__(json.dumps(value).encode())
        self.headers = headers(**values)


def run(*arguments, answers=()):
    """Exit code, output, log, the requests made and the waits."""
    sent, waits, answers = [], [], list(answers)

    def urlopen(request, timeout):
        sent.append((request.get_method(), request.full_url.partition('/repos/o/r')[2],
                     json.loads(request.data) if request.data else None))
        answer = answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer

    out, log = io.StringIO(), io.StringIO()
    clock = [0.0]

    def sleep(seconds):
        waits.append(seconds)
        clock[0] += seconds

    with patch.object(devlab_artifact, 'urlopen', urlopen), patch.dict('os.environ', GH_TOKEN='t'), \
            patch.object(devlab_artifact.time, 'sleep', sleep), \
            patch.object(devlab_artifact.time, 'monotonic', lambda: clock[0]), \
            redirect_stdout(out), redirect_stderr(log):
        code = devlab_status.main(['--repository', 'o/r', *arguments])
    return code, out.getvalue(), log.getvalue(), sent, waits


def status(state='failure', *options, answers):
    return run(*options, 'status', '--sha', SHA, '--state', state, '--description', 'd' * 200,
               '--url', 'https://example.org/run', answers=answers)


class StatusTest(unittest.TestCase):
    def spent(self, seconds):
        return error(**LIMITED, x_ratelimit_remaining='0', x_ratelimit_reset=str(1_800_000_000 + seconds),
                     x_ratelimit_used='5000', date='Fri, 15 Jan 2027 08:00:00 GMT')

    def test_request(self):
        code, out, log, sent, _ = status(answers=[Answer({}, x_ratelimit_used='41', x_ratelimit_remaining='4959')])
        self.assertEqual((code, out), (0, ''))
        self.assertEqual(sent, [('POST', f'/statuses/{SHA}', {
            'state': 'failure', 'context': 'devlab/functional', 'description': 'd' * 140,
            'target_url': 'https://example.org/run'})])
        self.assertIn('1 requests here; x-ratelimit-used 41, x-ratelimit-remaining 4959', log)

    def test_result_waits_out_the_hourly_limit(self):
        code, _, log, sent, waits = status(answers=[self.spent(3500), Answer({}, x_ratelimit_used='1')])
        self.assertEqual((code, len(sent)), (0, 2))
        self.assertGreater(waits[0], 3500)
        self.assertIn('x-ratelimit-used 5000 to 1', log)

    def test_result_that_cannot_be_set_fails(self):
        for answer in (error(403, b'{"message": "Resource not accessible by integration"}'), error(422),
                       URLError('unreachable')):
            code, _, log, _, waits = status(answers=[answer])
            self.assertEqual((code, waits), (1, []))
            self.assertIn('::error::', log)

    def test_pending_status_only_warns(self):
        for answer in (self.spent(1800), error(403), error(422), URLError('unreachable'), TimeoutError()):
            code, _, log, sent, waits = status('pending', '--optional', '--wait', '60', answers=[answer])
            self.assertEqual((code, len(sent), waits), (0, 1, []))
            self.assertIn('::warning::', log)

    def test_pending_status_retries_a_short_outage(self):
        code, _, log, sent, waits = status('pending', '--optional', '--wait', '60', answers=[error(502), Answer({})])
        self.assertEqual((code, len(sent)), (0, 2))
        self.assertLess(sum(waits), 60)
        self.assertNotIn('::warning::', log)


class LookupTest(unittest.TestCase):
    def test_role_prints_nothing_but_the_role(self):
        code, out, _, sent, _ = run('role', '--actor', 'app[bot]', answers=[error(503), Answer({'role_name': 'admin'})])
        self.assertEqual((code, out), (0, 'admin\n'))
        self.assertEqual(sent[0][1], '/collaborators/app%5Bbot%5D/permission')

    def test_unknown_role_is_no_role(self):
        for answer in (error(404), error(403), Answer({})):
            code, out, *_ = run('role', '--actor', 'x', answers=[answer])
            self.assertEqual((code, out), (1, ''))

    def test_revision_takes_one_request(self):
        for merge, line in (('m' * 40, 'm' * 40), (None, '')):
            code, out, _, sent, _ = run('revision', '--pr', '7', answers=[
                Answer({'head': {'sha': SHA}, 'merge_commit_sha': merge})])
            self.assertEqual((code, out, len(sent)), (0, f'head={SHA}\nmerge={line}\n', 1))


class CommentTest(unittest.TestCase):
    def comment(self, answers, text=devlab_status.MARKER + ' new'):
        with tempfile.TemporaryDirectory() as directory:
            body = Path(directory) / 'comment.md'
            body.write_text(text, encoding='utf-8')
            return run('comment', '--pr', '7', '--body', str(body), answers=answers)

    def row(self, id_, login='github-actions[bot]', body=devlab_status.MARKER + ' old'):
        return {'id': id_, 'user': {'login': login}, 'body': body}

    def test_updates_the_first_own_comment_on_a_later_page(self):
        first = [self.row(i, login='someone') for i in range(99)] + [self.row(99, body='other')]
        code, _, _, sent, _ = self.comment([Answer(first), Answer([self.row(200), self.row(201)]), Answer({})])
        self.assertEqual(code, 0)
        self.assertEqual([(m, p) for m, p, _ in sent], [
            ('GET', '/issues/7/comments?per_page=100&page=1'), ('GET', '/issues/7/comments?per_page=100&page=2'),
            ('PATCH', '/issues/comments/200')])

    def test_new_comment_is_not_repeated_after_a_gateway_error(self):
        code, _, _, sent, _ = self.comment([Answer([]), error(502)])
        self.assertEqual((code, [m for m, *_ in sent]), (1, ['GET', 'POST']))

    def test_comment_without_marker_is_refused(self):
        self.assertEqual(self.comment([], text='x')[0], 1)


if __name__ == '__main__':
    unittest.main()
