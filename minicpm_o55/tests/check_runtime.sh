#!/usr/bin/env bash
# Require matching library identity in /proc across all TP workers, not health alone.
set -euo pipefail
NAME=${NAME:-minicpm-o55-stage1}
PORT=${PORT:-18004}
curl --fail --silent "http://127.0.0.1:$PORT/health"
docker exec -i "$NAME" python - <<'PY'
import hashlib
import os
from pathlib import Path

lib = Path(os.environ['SHM_HCCL_LIB_PATH']).resolve()
print(lib, hashlib.sha256(lib.read_bytes()).hexdigest())
assert lib.name == 'libshm_hccl_v7.so'
assert os.environ['SHM_HCCL_FP16_REDUCE'] == '0'
workers = []
for process in sorted(Path('/proc').glob('[0-9]*')):
    try:
        mappings = (process / 'maps').read_text()
        title = (process / 'cmdline').read_bytes().split(b'\0')[0].decode(errors='replace')
    except (OSError, UnicodeError):
        continue
    entries = [r.split() for r in mappings.splitlines() if 'libshm_hccl' in r]
    if not entries:
        continue
    assert all(Path(row[-1]) == lib and int(row[4]) == lib.stat().st_ino for row in entries), entries
    print('mapped', process.name, title[:96])
    if 'worker' in title.lower() or 'tp' in title.lower():
        workers.append(title)
if len(workers) != 4:
    raise RuntimeError(f'Expected 4 TP mappings; identified {workers}')
PY
