#!/usr/bin/env bash
# Unit tests on every supported Python, on this machine, with uv (https://docs.astral.sh/uv/).
# CI covers Linux and Windows; run this on macOS before a release. Writes a short table to docs/local-tests.md.
set -euo pipefail
cd "$(dirname "$0")/.."
out=${1:-docs/local-tests.md}
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

sha=$(git rev-parse --short HEAD)
git diff --quiet HEAD -- src tests pyproject.toml || sha="$sha+dirty"
if command -v sw_vers >/dev/null; then os="$(sw_vers -productName) $(sw_vers -productVersion) $(uname -m)"; else os="$(uname -s) $(uname -r) $(uname -m)"; fi
day=$(date -u +%F)

status=0
rows=""
for v in 3.9 3.10 3.11 3.12 3.13; do
  uv venv -q --python "$v" "$tmp/py$v"
  VIRTUAL_ENV="$tmp/py$v" uv pip install -q -e ".[test]" fsspec
  if "$tmp/py$v/bin/python" -m pytest -q -p no:cacheprovider -m "not integration" >"$tmp/log$v" 2>&1; then r="pass"; else r="**FAIL**"; status=1; fi
  summary=$(tail -n 1 "$tmp/log$v" | sed -E 's/=+//g; s/ in [0-9.]+s.*//; s/^ +| +$//g')
  rows+="| $v | $r | $summary |"$'\n'
  echo "py$v: $r ($summary)"
done

cat >"$out" <<EOF
# Local test results

CI runs the unit tests on Linux (Python 3.9-3.13) and Windows. macOS is tested locally before each
release with \`make matrix\` ([scripts/local_matrix.sh](../scripts/local_matrix.sh)).

**$os** · commit \`$sha\` · $day

| Python | Result | Tests |
|---|---|---|
$rows
EOF
echo "wrote $out"
exit $status
