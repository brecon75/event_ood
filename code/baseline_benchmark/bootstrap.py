"""Clone exact public upstream revisions. python -m baseline_benchmark.bootstrap"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess

HERE = Path(__file__).resolve().parent


def git(*args, cwd=None):
    return subprocess.check_output(['git', *args], cwd=cwd, text=True).strip()


def text_hash(path):
    # Git checkouts can use CRLF on Windows and LF on Linux.
    return hashlib.sha256(Path(path).read_bytes().replace(b'\r\n', b'\n')).hexdigest()


def verify_sources():
    sources = json.loads((HERE / 'sources.json').read_text())
    for source in sources:
        path = HERE / 'upstream' / source['directory']
        if (path / '.git').exists():
            actual = git('rev-parse', 'HEAD', cwd=path)
            if actual != source['commit']:
                raise RuntimeError(f'{path}: expected {source["commit"]}, got {actual}')
            if git('status', '--porcelain', '--untracked-files=no', cwd=path):
                raise RuntimeError(f'{path}: upstream tracked files modified')
        elif not path.exists():
            raise FileNotFoundError(f'Missing {path}; run python -m baseline_benchmark.bootstrap')
        # Verify vendored source and license files against the pinned hashes.
        for relative, digest in source['files'].items():
            file = path / relative
            if not file.is_file() or text_hash(file) != digest:
                raise RuntimeError(f'Missing/changed pinned source: {file}')
    return sources


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--verify', action='store_true')
    args = p.parse_args()
    sources = json.loads((HERE / 'sources.json').read_text())
    if not args.verify:
        for source in sources:
            path = HERE / 'upstream' / source['directory']
            if path.exists():
                continue
            path.parent.mkdir(parents=True, exist_ok=True)
            env = {**os.environ, 'GIT_LFS_SKIP_SMUDGE': '1'}
            subprocess.run(['git', 'clone', '--no-checkout', '--filter=blob:none', source['url'], str(path)], check=True, env=env)
            subprocess.run(['git', 'checkout', '--detach', source['commit']], cwd=path, check=True, env=env)
    verify_sources()
    print('All upstream revisions verified.')


if __name__ == '__main__':
    main()
