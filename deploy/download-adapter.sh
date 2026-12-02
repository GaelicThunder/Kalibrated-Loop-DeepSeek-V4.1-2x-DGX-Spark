#!/usr/bin/env bash
# Download Jason Titus' official R5-A@300 loop adapter (136 MB) and verify SHA-256 checksums.
set -euo pipefail
DEST="${1:-./r5a-000300}"
mkdir -p "$DEST"
URL="https://github.com/jasontitus/dsv41-loop-eval/releases/latest/download/dsv41-loop-adapter-r5a-000300.tar.gz"
echo "Downloading R5-A@300 loop adapter from jasontitus/dsv41-loop-eval -> $DEST"
curl -fL "$URL" | tar xz --strip-components=1 -C "$DEST"
echo "Verifying SHA-256 against loop.json..."
python3 - "$DEST" <<'PY'
import hashlib, json, pathlib, sys
root = pathlib.Path(sys.argv[1])
meta = json.loads((root / "loop.json").read_text())
checks = [
    (root / "entry.safetensors", meta["entry_sha256"]),
    (root / "core/adapter.safetensors", meta["adapters"]["core"]["adapter_sha256"]),
    (root / "coda/adapter.safetensors", meta["adapters"]["coda"]["adapter_sha256"]),
]
for path, expected in checks:
    got = hashlib.sha256(path.read_bytes()).hexdigest()
    assert got == expected, f"SHA-256 mismatch for {path}: {got} != {expected}"
    print(f"  OK {path.relative_to(root)} ({got[:16]}...)")
print("All R5-A@300 adapter checksums verified.")
PY
