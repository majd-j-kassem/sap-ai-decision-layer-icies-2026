#!/usr/bin/env bash
# Usage: bash run.sh /path/to/uppaal/bin/verifyta     (license: run `verifyta --lease 168 --key KEY` once)
V="${1:-verifyta}"; cd "$(dirname "$0")"
for f in sla_*_T*.xml; do
  echo "== $f"
  "$V" "$f" sla.q 2>&1 | grep -E "Formula is|Verifying formula|error|Error|syntax" | sed 's/^ *//' | paste - - 2>/dev/null || "$V" "$f" sla.q 2>&1 | tail -20
done
