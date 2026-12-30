#!/usr/bin/env bash
set -euo pipefail

export PYTHONDONTWRITEBYTECODE=1
export PYTHONHASHSEED=0
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

# 1. Refuse python3 -O and PYTHONOPTIMIZE=1 (must exit 2)
set +e
python3 -B -O src/prove_t1_mixing.py --verify >/dev/null 2>&1
RC_O=$?
PYTHONOPTIMIZE=1 python3 -B src/prove_t1_mixing.py --verify >/dev/null 2>&1
RC_ENV=$?
set -e
test "$RC_O" -eq 2
test "$RC_ENV" -eq 2
echo "PY_O_REFUSED=True (exit=$RC_O)"
echo "PYTHONOPTIMIZE_REFUSED=True (exit=$RC_ENV)"

# 2. Bytecode count before
PYC_BEFORE="$(find . -path './.git' -prune -o \( -name '*.pyc' -o -name '*.pyo' -o -name '__pycache__' \) -print | wc -l | tr -d ' ')"
echo "PYC_COUNT_BEFORE=${PYC_BEFORE}"
test "$PYC_BEFORE" -eq 0

# 3. Manifest SHA-256 verification
python3 -u -B src/build_manifest.py --verify

# 4. Zero-warning ISO C++17 build & byte-exact replay in temp directory
TMPD="$(mktemp -d)"
trap 'rm -rf "$TMPD"' EXIT
g++ -std=c++17 -O2 -Wall -Wextra -Wpedantic -Werror src/cpp17_nedm_crosscheck.cpp -o "$TMPD/cpp17_nedm_crosscheck"
"$TMPD/cpp17_nedm_crosscheck" "$TMPD/cpp17_crosscheck.json"
diff -u data/cpp17_crosscheck.json "$TMPD/cpp17_crosscheck.json"
echo "CPP17_ZERO_WARNING_BUILD=OK"

# 4b. Verify archived synthetic benchmark generator solve.cpp compiles and passes built-in smoke mode
g++ -O2 -fopenmp benchmark/solve.cpp -o "$TMPD/solve"
OMP_NUM_THREADS=1 "$TMPD/solve" 2359 0 "$TMPD/solve_smoke.json" test
python3 -u -B -c '
import json, sys
from pathlib import Path
d = json.loads(Path(sys.argv[1]).read_text())
assert d["pc"] == 2359 and d["task"] == 0 and len(d["rows"]) == 8 and len(d["columns"]) == 9
print("BENCHMARK_SOLVE_SMOKE=OK")
' "$TMPD/solve_smoke.json"

# 5. Offline SymPy, 80-dps Arb, and dynamic primary-source verifiers
python3 -u -B src/prove_t1_mixing.py --verify
python3 -u -B src/prove_t2_gevp.py --verify
python3 -u -B src/prove_t3_chiral_fv.py --verify
python3 -u -B src/prove_t4_topology.py --verify
python3 -u -B src/prove_t5_pivot_audit.py --verify
python3 -u -B src/audit_primary_sources.py --verify

# 6. 32-test tamper suite, leak scan, forbidden-file check, C++17 parity, and Markdown math balance
python3 -u -B src/tamper_and_leak_checks.py --verify

# 7. Bytecode count after
PYC_AFTER="$(find . -path './.git' -prune -o \( -name '*.pyc' -o -name '*.pyo' -o -name '__pycache__' \) -print | wc -l | tr -d ' ')"
echo "PYC_COUNT_AFTER=${PYC_AFTER}"
test "$PYC_AFTER" -eq 0

echo "ALL_CHECKS_PASSED"
