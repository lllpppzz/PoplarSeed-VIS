"""Verify the checksums of the deposited Supplementary Data S2 files."""

import hashlib
from pathlib import Path


def main():
    root = Path(__file__).resolve().parent
    manifest = (root / 'SHA256SUMS.txt').read_text(encoding='utf-8')
    checked = 0
    for line in manifest.splitlines():
        if not line:
            continue
        expected, name = line.split('  ', 1)
        payload = root / name
        if hashlib.sha256(payload.read_bytes()).hexdigest() != expected:
            raise SystemExit(f'Checksum mismatch: {name}')
        checked += 1
    print(f'Verified {checked} Supplementary Data S2 files.')


if __name__ == '__main__':
    main()
