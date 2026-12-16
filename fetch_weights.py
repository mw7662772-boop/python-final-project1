"""Download openclip.npz (~585 MiB) from the GitHub Release and verify its SHA-256.

Usage:
    python fetch_weights.py                 # writes ./openclip.npz
    python fetch_weights.py --output D:/models/openclip.npz
    python fetch_weights.py --force         # re-download even if already valid
"""
import argparse
import hashlib
import os
from pathlib import Path
import sys
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parent
DEFAULT_URL = os.environ.get(
    'OPENCLIP_WEIGHTS_URL',
    'https://github.com/mw7662772-boop/python-final-project1/releases/download/v1.0/openclip.npz',
)
EXPECTED_SIZE = 613030292
EXPECTED_SHA256 = '462e438871d75a33e1d98ad7c02101d1e6b31476214167fc79747f4030a964bd'
CHUNK = 8 * 1024 * 1024
MIB = 1024 * 1024


def sha256_of(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(CHUNK), b''):
            digest.update(chunk)
    return digest.hexdigest()


def download(url, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + '.part')
    request = Request(url, headers={'User-Agent': 'openclip-numpy-weights-fetcher'})
    try:
        with urlopen(request, timeout=60) as response, partial.open('wb') as out:
            total = int(response.headers.get('Content-Length') or 0)
            done = 0
            started = time.monotonic()
            last = 0.0
            while True:
                chunk = response.read(CHUNK)
                if not chunk:
                    break
                out.write(chunk)
                done += len(chunk)
                now = time.monotonic()
                if now - last >= 1.0 or (total and done == total):
                    last = now
                    speed = done / max(now - started, 1e-6) / MIB
                    if total:
                        print(f'\r  {done / MIB:7.1f} / {total / MIB:.1f} MiB '
                              f'({done * 100.0 / total:5.1f}%)  {speed:5.1f} MiB/s', end='', flush=True)
                    else:
                        print(f'\r  {done / MIB:7.1f} MiB  {speed:5.1f} MiB/s', end='', flush=True)
            print()
    except BaseException:
        partial.unlink(missing_ok=True)
        raise
    partial.replace(target)


def verify(path):
    size = Path(path).stat().st_size
    digest = sha256_of(path)
    return size == EXPECTED_SIZE and digest == EXPECTED_SHA256, size, digest


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--output', type=Path, default=ROOT / 'openclip.npz', help='destination file')
    parser.add_argument('--url', default=DEFAULT_URL, help='release asset URL')
    parser.add_argument('--force', action='store_true', help='re-download even if the existing file verifies')
    args = parser.parse_args()
    target = args.output

    if target.is_file() and not args.force:
        ok, size, digest = verify(target)
        if ok:
            print(f'Already present and verified: {target} ({size} bytes, sha256={digest})')
            return
        print(f'Existing {target} is incomplete or does not match the expected checkpoint; downloading again.')

    print(f'Downloading openclip.npz (~585 MiB) to {target}')
    print(f'  from {args.url}')
    try:
        download(args.url, target)
    except (HTTPError, URLError, TimeoutError, OSError) as exc:
        raise SystemExit(f'Download failed: {exc}\n'
                         f'You can also download the file manually from {args.url}\n'
                         f'and save it as {target}, then re-run this script to verify it.')

    ok, size, digest = verify(target)
    if not ok:
        target.unlink(missing_ok=True)
        raise SystemExit(f'Verification failed: size={size} (expected {EXPECTED_SIZE}), '
                         f'sha256={digest} (expected {EXPECTED_SHA256}).\n'
                         'The file was removed; please retry the download.')
    print(f'Verified {target.name}: {size} bytes, sha256={digest}')


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        print('\nInterrupted; partial download removed.', file=sys.stderr)
        raise SystemExit(130)
