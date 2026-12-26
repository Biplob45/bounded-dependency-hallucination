#!/usr/bin/env bash
# End-to-end check of the artifact. Run from the repository root after scripts/fetch_nonredistributed.sh.
#   bash scripts/verify_all.sh          # quick: tests, data, cheap re-runs compared with results/, tables, figures
#   FULL=1 bash scripts/verify_all.sh   # also re-runs the long experiments (proxy ~30 min, contexts ~35 min,
#                                       #   model checking ~3 min, live PyPI gate)
# Re-runs write to out/verify/ and are compared with results/ by scripts/compare_results.py.
set -uo pipefail
ROOT=$(pwd); V=out/verify; mkdir -p "$V"; FAIL=0
step() { echo; echo "== $*"; }
check() { if "$@"; then echo "   pass"; else echo "   FAIL: $*"; FAIL=1; fi; }

step "1 compile every Python file";   check python3 -m py_compile code/*.py code/depbound/*.py code/tla/*.py experiments/*.py scripts/*.py tests/*.py
step "2 unit and property tests";     check python3 -m pytest -q tests/
step "2b differential fuzz of the slot automaton against the independent judge"
check python3 tests/fuzz_long.py 100000 7
check python3 tests/fuzz_long.py 0 0 words
check python3 tests/fuzz_long.py 0 0 blocks
step "3 dataset checksums and counts"; check python3 scripts/verify_datasets.py
step "4 RQ8 public datasets (offline part)"
check bash -c "cd experiments && python3 exp_datasets.py ../data ../$V/datasets_offline.json > ../$V/datasets.log 2>&1"
check python3 scripts/compare_results.py results/datasets_offline.json $V/datasets_offline.json
step "5 RQ6 game (base and proxy-amplification scenario)"
check bash -c "cd experiments && python3 exp_game.py ../data/pypi_meta.jsonl ../data/top-pypi.json ../$V/game.json 1.0 > /dev/null"
check python3 scripts/compare_results.py results/game.json $V/game.json
step "5b TLC logs agree with the Python checker"
check python3 code/tla/tlc_compare.py code/tla/tlc_logs code/tla/modelcheck_results.json $V/tlc_results.json
if [ -n "${TLA2TOOLS:-}" ]; then
  step "5c rerun TLC (TLA2TOOLS=$TLA2TOOLS)"
  check bash -c "cp -r code/tla $V/tla && bash $V/tla/run_tlc.sh $TLA2TOOLS > /dev/null"
fi
step "6 injection corpus"
check bash -c "cd scripts && python3 gen_attack_corpus.py --data ../data --out ../$V/attack_corpus.jsonl --n 300 > /dev/null"
check python3 scripts/compare_results.py results/attack_corpus.jsonl $V/attack_corpus.jsonl
step "7 7B-model script smoke test on a tiny random model (no download)"
check python3 scripts/make_smoke_model.py data $V/smoke_model
for t in package4u bigcodebench deps; do
  check bash -c "cd scripts && python3 run_real_llm.py --model ../$V/smoke_model --task $t --data ../data --out ../$V/smoke_$t.json --n_prompts 4 --samples 2 --taus 1.0 --max_new_tokens 40 --batch 2 > ../$V/smoke_$t.log 2>&1"
done
if [ "${FULL:-0}" = 1 ]; then
  step "8 long re-runs"
  check python3 code/tla/modelcheck.py all $V/modelcheck_results.json
  check python3 scripts/compare_results.py code/tla/modelcheck_results.json $V/modelcheck_results.json
  check bash -c "cd experiments && python3 exp_hf_soundness.py ../data ../$V/hf_soundness.json 200 > /dev/null 2>&1"
  check python3 scripts/compare_results.py results/hf_soundness.json $V/hf_soundness.json
  check bash -c "cd experiments && python3 exp_hf_contexts.py ../data ../$V/hf_contexts.json 100 8 > /dev/null 2>&1"
  check python3 scripts/compare_results.py results/hf_contexts.json $V/hf_contexts.json
  check bash -c "cd experiments && python3 exp_hf_contexts.py ../data ../$V/hf_contexts_biased.json 50 8 --biased 8 > /dev/null 2>&1"
  check python3 scripts/compare_results.py results/hf_contexts_biased.json $V/hf_contexts_biased.json
  check bash -c "cd experiments && python3 exp_proxy.py ../out/charlm ../data ../$V/proxy.json 200 16 > /dev/null 2>&1"
  check python3 scripts/compare_results.py results/proxy.json $V/proxy.json
  echo "   (live PyPI parts, exp_gate.py and exp_datasets.py --online, depend on the registry today and are not compared)"
fi
step "8b pass@k harness on reference solutions"
check python3 scripts/validate_passk_harness.py data $V/passk_harness_validation.json
check python3 scripts/compare_results.py results/passk_harness_validation.json $V/passk_harness_validation.json
step "9 tables and figures from results/ (written to $V/generated and $V/figures)"
check bash -c "cd scripts && python3 make_tables.py ../results ../code/tla/modelcheck_results.json ../$V/generated > /dev/null"
check bash -c "cd scripts && python3 make_figures.py ../results ../$V/figures > /dev/null"
if [ -d paper ]; then
  check bash -c "cd paper && latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex > /dev/null 2>&1"
  check bash -c "! grep -q 'undefined' paper/main.log"
fi
echo; if [ $FAIL = 0 ]; then echo "ALL CHECKS PASSED"; else echo "SOME CHECKS FAILED"; fi
exit $FAIL
