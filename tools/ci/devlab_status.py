#!/usr/bin/env python3
"""GitHub API calls of the functional run: who may start it, and its status and comment.

  role      the repository role of each --actor, one per line
  status    set the commit status devlab/functional on --sha
  publish   the same with the result, then write --body to the one Devlab
            comment of pull request --pr

Request limits, outages and dropped connections are waited out for at most
--wait seconds in total. Then the command fails, unless --optional is given: it
warns and succeeds. `publish` also stops waiting once --sha is no longer the
head of the pull request, because the run of the new head waits for this one.
"""

import argparse
from contextlib import redirect_stdout
from http.client import HTTPException
from pathlib import Path
import os
import random
import re
import subprocess
import sys
import time
from urllib.error import HTTPError
from urllib.parse import quote

from devlab_artifact import GitHub

MARKER = '<!-- devlab-functional -->'
STATES = ('pending', 'success', 'failure', 'error')


class Superseded(ValueError):
    """The pull request has a newer head."""


def call(github, deadline, path, **request):
    """One API call. Unless it says `once`, repeating it does no harm, so a
    dropped connection and an internal error are retried as well."""
    retries = 0
    while True:
        try:
            return github.api(path, deadline=deadline, **request)
        except (OSError, HTTPException) as error:
            if request.get('once') or isinstance(error, HTTPError) and error.code != 500:
                raise
            delay = min(15 * 2 ** retries, 300) + random.uniform(1, 10)
            if retries >= 6 or time.monotonic() + delay > deadline:
                raise
            print(f'GitHub API: {type(error).__name__}: {error}; retrying in {delay:.0f}s', flush=True)
            (github.pause or time.sleep)(delay)
            retries += 1


def moved(repository, pr, sha):
    """Whether pull request `pr` has another head than `sha`. Git does not use the API quota."""
    try:
        answer = subprocess.run(['git', 'ls-remote', f'https://github.com/{repository}.git', f'refs/pull/{pr}/head'],
                                capture_output=True, text=True, timeout=30, check=True,
                                env={**os.environ, 'GIT_TERMINAL_PROMPT': '0'}).stdout.split()
    except (OSError, subprocess.SubprocessError):
        return False
    return bool(answer) and answer[0] != sha


def watchful_pause(repository, pr, sha):
    def pause(seconds):
        end = time.monotonic() + seconds
        while (left := end - time.monotonic()) > 0:
            if moved(repository, pr, sha):
                raise Superseded(f'{sha} is no longer the head of #{pr}; its result is not published')
            time.sleep(min(left, 60))
    return pause


def role(github, args, deadline):
    roles = {actor: call(github, deadline, f"/collaborators/{quote(actor, safe='')}/permission")['role_name']
             for actor in dict.fromkeys(args.actor)}
    return '\n'.join(str(roles[actor]) for actor in args.actor)


def status(github, args, deadline):
    call(github, deadline, f'/statuses/{args.sha}', data={
        'state': args.state, 'context': 'devlab/functional',
        'description': args.description[:140], 'target_url': args.url})


def publish(github, args, deadline):
    github.pause = watchful_pause(args.repository, args.pr, args.sha)
    # Merging requires the status, so it goes first.
    status(github, args, deadline)
    comment(github, args, deadline)


def comment(github, args, deadline):
    body = args.body.read_text(encoding='utf-8')
    if not body.startswith(MARKER):
        raise ValueError('the comment lacks its marker')
    page = 1
    while True:
        rows = call(github, deadline, f'/issues/{args.pr}/comments?per_page=100&page={page}')
        for row in rows:
            if row['user'] and row['user']['login'] == 'github-actions[bot]' and row['body'].startswith(MARKER):
                call(github, deadline, f"/issues/comments/{row['id']}", data={'body': body}, method='PATCH')
                return
        if len(rows) < 100:
            break
        page += 1
    call(github, deadline, f'/issues/{args.pr}/comments', data={'body': body}, once=True)


def digits(value):
    if not re.fullmatch('[0-9]+', value):
        raise argparse.ArgumentTypeError('not a number')
    return value


def commit(value):
    if not re.fullmatch('[0-9a-f]{40}', value):
        raise argparse.ArgumentTypeError('not a commit')
    return value


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--repository', default=os.environ.get('GITHUB_REPOSITORY'))
    parser.add_argument('--wait', type=int, default=3900,
                        help='seconds; the default outlasts the hourly limit')
    parser.add_argument('--optional', action='store_true')
    commands = parser.add_subparsers(dest='command', required=True)
    commands.add_parser('role').add_argument('--actor', action='append', required=True)
    for name in ('status', 'publish'):
        command = commands.add_parser(name)
        command.add_argument('--sha', type=commit, required=True)
        command.add_argument('--state', choices=STATES, required=True)
        command.add_argument('--description', required=True)
        command.add_argument('--url', required=True)
    command.add_argument('--pr', type=digits, required=True)
    command.add_argument('--body', type=Path, required=True)
    args = parser.parse_args(argv)
    github = GitHub(args.repository)
    command = {'role': role, 'status': status, 'publish': publish}[args.command]
    try:
        # The caller reads standard output; messages about waiting go to the log.
        with redirect_stdout(sys.stderr):
            answer = command(github, args, time.monotonic() + args.wait)
    except (OSError, HTTPException, ValueError, KeyError, TypeError) as error:
        kind = 'warning' if args.optional else 'error'
        print(f'::{kind}::GitHub API, {args.command}: {type(error).__name__}: {error}', file=sys.stderr)
        return 0 if args.optional else 1
    finally:
        print(github.usage(), file=sys.stderr)
    if answer:
        print(answer)
    return 0


if __name__ == '__main__':
    sys.exit(main())
