#!/usr/bin/env bash
# Run TLC on every configuration with the observer view, then compare with the Python checker.
#   usage: bash run_tlc.sh /path/to/tla2tools.jar
# One worker, so that TLC's breadth-first search returns a shortest counterexample.
set -euo pipefail
JAR=${1:-tla2tools.jar}
cd "$(dirname "$0")"
mkdir -p tlc_logs
for c in Hardened HardenedSquat Naive NaiveUntrusted NonAtomic; do
  echo "TLC $c"
  java -Xmx8g -XX:+UseParallelGC -cp "$JAR" tlc2.TLC -workers 1 \
       -metadir "$(mktemp -d)" -config "${c}View.cfg" MCInstall.tla > "tlc_logs/$c.log" 2>&1 || true
done
python3 tlc_compare.py tlc_logs modelcheck_results.json tlc_results.json
