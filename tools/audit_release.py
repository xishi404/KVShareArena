"""Check the tracked release for unexpected files and common secret formats.

Only file names and categories are printed on failure, never matched values.
This check supplements review; it is not a guarantee that arbitrary content is safe.
"""
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# Top-level entries of the public release; anything else needs review before it is published.
ALLOWED_TOP = {'.github', '.gitignore', 'CITATION.cff', 'CONTRIBUTING.md', 'LICENSE', 'NOTICE', 'README.md',
               'data', 'docs', 'examples', 'kvsharearena', 'leaderboard', 'licenses', 'pyproject.toml',
               'tests', 'tools'}
PATTERNS = {
    'private key': re.compile(rb'-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----'),
    'GitHub token': re.compile(rb'(?:ghp_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{30,})'),
    'API key': re.compile(rb'sk-[A-Za-z0-9_-]{35,}'),
    'Hugging Face token': re.compile(rb'hf_[A-Za-z0-9]{30,}'),
    'personal path': re.compile(rb'/(?:Users|home)/[A-Za-z0-9._-]+/'),
}
MAX_BYTES = 50 * 1024 * 1024


def main():
    files = subprocess.check_output(['git', 'ls-files', '-z'], cwd=ROOT).decode().split('\0')
    problems, count, size = [], 0, 0
    for name in filter(None, files):
        p = ROOT / name
        if name.split('/')[0] not in ALLOWED_TOP or p.name == '.DS_Store':
            problems.append((name, 'unexpected file'))
        if p.is_symlink():
            problems.append((name, 'symlink'))
            continue
        data = p.read_bytes()
        count += 1
        size += len(data)
        if len(data) > MAX_BYTES:
            problems.append((name, 'file larger than 50 MiB'))
        for label, pattern in PATTERNS.items():
            if pattern.search(data):
                problems.append((name, label))
    for name, reason in problems:
        print(f'REVIEW {name}: {reason}')
    if not count:
        raise SystemExit('No tracked files. Stage the release before auditing.')
    if problems:
        raise SystemExit(f'{len(problems)} release audit issue(s)')
    print(f'PASS: {count} tracked files, {size / 1024 / 1024:.1f} MiB; no unexpected files or matched credentials/paths.')


if __name__ == '__main__':
    main()
