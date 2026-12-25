#!/usr/bin/env python3
"""GitHub API calls of the functional run: who may start it, what it tests, and its status and comment.

  role      the repository role of --actor
  revision  head= and merge= of pull request --pr
  status    set the commit status devlab/functional on --sha
  comment   write --body to the pull request's one Devlab comment

Rate limits and outages are waited out for at most --wait seconds. Then the
command fails, unless --optional is given: it warns and succeeds.
"""

import argparse
from contextlib import redirect_stdout
from http.client import HTTPException
from pathlib import Path
import os
import re
import sys
import time
from urllib.parse import quote

from devlab_artifact import GitHub

MARKER = '<!-- devlab-functional -->'
STATES = ('pending', 'success', 'failure', 'error')


def role(github, args, deadline):
    return github.api(f"/collaborators/{quote(args.actor, safe='')}/permission", deadline=deadline)['role_name']


def revision(github, args, deadline):
    pull = github.api(f'/pulls/{args.pr}', deadline=deadline)
    return f"head={pull['head']['sha']}\nmerge={pull['merge_commit_sha'] or ''}"


def status(github, args, deadline):
    github.api(f'/statuses/{args.sha}', deadline=deadline, data={
        'state': args.state, 'context': 'devlab/functional',
        'description': args.description[:140], 'target_url': args.url})


def comment(github, args, deadline):
    body = args.body.read_text(encoding='utf-8')
    if not body.startswith(MARKER):
        raise ValueError('the comment lacks its marker')
    page = 1
    while True:
        rows = github.api(f'/issues/{args.pr}/comments?per_page=100&page={page}', deadline=deadline)
        for row in rows:
            if row['user'] and row['user']['login'] == 'github-actions[bot]' and row['body'].startswith(MARKER):
                github.api(f"/issues/comments/{row['id']}", data={'body': body}, method='PATCH', deadline=deadline)
                return
        if len(rows) < 100:
            break
        page += 1
    github.api(f'/issues/{args.pr}/comments', data={'body': body}, deadline=deadline, once=True)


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
    commands.add_parser('role').add_argument('--actor', required=True)
    commands.add_parser('revision').add_argument('--pr', type=digits, required=True)
    command = commands.add_parser('status')
    command.add_argument('--sha', type=commit, required=True)
    command.add_argument('--state', choices=STATES, required=True)
    command.add_argument('--description', required=True)
    command.add_argument('--url', required=True)
    command = commands.add_parser('comment')
    command.add_argument('--pr', type=digits, required=True)
    command.add_argument('--body', type=Path, required=True)
    args = parser.parse_args(argv)
    github = GitHub(args.repository)
    call = {'role': role, 'revision': revision, 'status': status, 'comment': comment}[args.command]
    try:
        # The caller reads standard output; messages about waiting go to the log.
        with redirect_stdout(sys.stderr):
            answer = call(github, args, time.monotonic() + args.wait)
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
