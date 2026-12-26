# Bounded Dependency Hallucination: code, data and results

**Archived on Zenodo:** https://doi.org/10.5281/zenodo.25655978

Code, data and result files for the paper

> Md. Badiuzzaman Biplob and Atiqur Rahman. *Bounded Dependency Hallucination: Certified Trust-Gated Decoding,
> Squat Amplification, and a Model-Checked Install Gate for LLM-Generated Code.* Manuscript submitted to IEEE
> Transactions on Dependable and Secure Computing.

Every number, table and figure in the paper is written by `scripts/make_tables.py` and `scripts/make_figures.py`
from a file in `results/`; nothing is typed in by hand. `VERIFICATION.md` records what was re-run from a clean
copy before release, what matched, what changed and what was not verified.

> **Two large data files are not in the file list above.** `data/pypi_simple.json` (47 MB) and
> `data/raw/osv/PyPI_all.zip` (39 MB) are over GitHub's browser upload limit. The complete copy, with both files
> in place, is `depbound_release.zip`, attached to release v1.0.0 of this repository and archived on Zenodo.
> Use that copy to run the scripts.

## Layout
| Path | What it is |
|---|---|
| `code/depbound/names.py` | PEP 503 normalisation, sorted name index with prefix queries |
| `code/depbound/constrained.py` | Slot automaton (option allow-list), token trie, `TrustConstrainedLogitsProcessor` (Hugging Face) |
| `code/depbound/judge.py` | Independent judge: what a shell and pip would install from a line or requirements block |
| `code/depbound/proxy_engine.py`, `charlm.py` | Character-level proxy model and its exact sampling and probability engine |
| `code/depbound/game.py` | Stackelberg squatting game: threshold, zero-squat coverage, solver, agent simulation |
| `code/depbound/gate.py` | Install gate prototype (trust check, hash pinning, PEP 740 provenance lookup) |
| `code/depbound/passk.py` | Unbiased pass@k, sandboxed execution, HumanEval/MBPP loaders |
| `code/tla/` | TLA+ specification (`InstallPipeline.tla`, `MCInstall.tla`), TLC configurations, TLC logs and comparison, Python explicit-state checker |
| `code/train_charlm.py`, `out/charlm/` | Training script and the trained proxy model used in the paper |
| `experiments/` | One script per experiment in the paper |
| `scripts/run_real_llm.py`, `scripts/kaggle_plan.py`, `scripts/certificate_all_n.py`, `scripts/sevenb_stats.py`, `notebooks/kaggle_7b_*.ipynb` | 7B-model experiments (RQ9; see below) |
| `scripts/fetch_nonredistributed.sh` | Downloads the two inputs not included here, at the exact versions used, and checks them |
| `scripts/fetch_datasets.sh` | Downloads every dataset from its publisher (the living sources come as new snapshots) |
| `scripts/verify_datasets.py`, `data/MANIFEST.json` | SHA-256, size, licence, source and record count of every data file |
| `scripts/verify_all.sh`, `scripts/compare_results.py` | One-command end-to-end check; re-runs compared with `results/` |
| `scripts/validate_passk_harness.py` | pass@k harness check on reference solutions |
| `scripts/export_derived.py` | Writes `data/derived/` (the trust set T and the long-tail prompt list) from the snapshot |
| `tests/test_core.py`, `tests/test_mask_boundary.py`, `tests/fuzz_long.py` | Unit, property and differential-fuzz tests, token-boundary tests of the masking processor; long differential fuzz |
| `results/` | Result files of every run reported in the paper; `results/history/` keeps earlier runs mentioned in `VERIFICATION.md` |

## Setup
Python 3.10 or newer (the runs used 3.13): `pip install -r requirements.txt`.
For the TLC model check, Java 11 or newer and `tla2tools.jar` (TLC 2.15 was used).

```bash
bash scripts/fetch_nonredistributed.sh   # Package4U prompts and the PyPI download ranking, then checks all data
bash scripts/verify_all.sh               # tests, quick re-runs compared with results/, tables and figures
FULL=1 bash scripts/verify_all.sh        # also the long re-runs (several hours on a 4-core CPU)
```

## Datasets
| Id | Dataset | Records | Licence | Here |
|---|---|---|---|---|
| D1 | Package4U prompts (Spracklen et al., USENIX Security 2025) | 19,084 prompts | MIT per its README; no LICENSE file | fetched by `scripts/fetch_nonredistributed.sh` (commit `4b34474`) |
| D2 | BigCodeBench v0.1.0 | 1,140 tasks | Apache-2.0 | `data/raw/bigcodebench/` |
| D2 | DS-1000 | 1,000 tasks | CC BY-SA 4.0 | `data/raw/ds1000/` |
| D3 | OpenSSF Malicious Packages, OSV PyPI export (2026-12-12) | 27,277 records, 12,179 `MAL-*`, 25 withdrawn | Apache-2.0 | `data/raw/osv/` |
| D4 | PyPI Simple API snapshot (API 1.4, 2026-12-12) | 964,856 projects | PyPI public data | `data/pypi_simple.json` |
| D4 | Top-15k PyPI projects by downloads (hugovk/top-pypi-packages, update of 2026-12-01) | 15,000 | no licence file | fetched by `scripts/fetch_nonredistributed.sh` (commit `5993325`) |
| D4 | PyPI JSON metadata of the top-15k (2026-12-12) | 15,000 (4 no longer on PyPI) | PyPI public data | `data/pypi_meta.jsonl` |
| – | Trust set T (14,539 names) and long-tail prompt list, derived from D4 | – | derived | `data/derived/` |
| – | HumanEval; MBPP (pass@k harness) | 164; 974 | MIT; Apache-2.0 (repository) | `data/` |

`data/LICENSES.md` gives each licence and its source. The registry, the download ranking and the OSV export
change daily; `verify_datasets.py` reports a newer snapshot instead of failing, and the paper states the
snapshot dates.

## Experiments
All commands from the repository root unless noted. Runtimes are for a 4-core CPU.

| Paper | Status | Command |
|---|---|---|
| Model checking | run | `python code/tla/modelcheck.py all code/tla/modelcheck_results.json` (~3 min) |
| same, with TLC | run | `bash code/tla/run_tlc.sh /path/to/tla2tools.jar` (~6 min) |
| RQ1 BPE soundness | run | `cd experiments && python exp_hf_soundness.py ../data ../results/hf_soundness.json 200` |
| Proxy model training | run | `python code/train_charlm.py data/pypi_meta.jsonl out/charlm 8` (3,096 steps; about 50 minutes on an idle 4-core CPU, and the trained model is included in `out/charlm/`) |
| RQ2–RQ5 proxy | run | `cd experiments && python exp_proxy.py ../out/charlm ../data ../results/proxy.json 200 16` (~30–60 min) |
| RQ6 game | run | `cd experiments && python exp_game.py ../data/pypi_meta.jsonl ../data/top-pypi.json ../results/game.json 1.0`, and `... ../results/game_gamma_proxy.json 12.72` |
| RQ7 gate on live PyPI | run (results depend on the day) | `cd experiments && python exp_gate.py ../data ../results/gate.json` |
| RQ8 public datasets | run (live part depends on the day) | `cd experiments && python exp_datasets.py ../data ../results/datasets.json --online` |
| RQ8 mask on real prompts | run | `cd experiments && python exp_hf_contexts.py ../data ../results/hf_contexts.json 100 8` |
| RQ8 name-biased model with unmasked control | run | `cd experiments && python exp_hf_contexts.py ../data ../results/hf_contexts_biased.json 50 8 --biased 8` |
| pass@k harness check | run | `python scripts/validate_passk_harness.py data results/passk_harness_validation.json` |
| Attack corpus | run | `cd scripts && python gen_attack_corpus.py --data ../data --out ../results/attack_corpus.jsonl --n 300` |
| RQ9 7B models: dependency prompts, injection, Package4U, BigCodeBench, HumanEval, MBPP | run on Kaggle (two T4 GPUs, about 6 to 7 hours per model) | `notebooks/kaggle_7b_runs.ipynb` (Qwen) and `notebooks/kaggle_7b_deepseek.ipynb` (DeepSeek), or `scripts/run_real_llm.py`; then, from `scripts/`, for each of `real_7b` and `real_7b_deepseek`: `python certificate_all_n.py ../results/real_7b` and `python sevenb_stats.py ../results/real_7b ../data` (about 10 minutes; it runs every HumanEval and MBPP sample again) |

Then regenerate tables and figures (into a folder of your choice):
```bash
cd scripts && python make_tables.py ../results ../code/tla/modelcheck_results.json ../generated \
  && python make_figures.py ../results ../figures
```

## 7B-model experiments (RQ9)
`scripts/kaggle_plan.py` holds the plan, and `notebooks/kaggle_7b_runs.ipynb` runs it on Kaggle's free GPUs with
Qwen2.5-Coder-7B-Instruct in fp16; `notebooks/kaggle_7b_deepseek.ipynb` runs the same plan with
DeepSeek-Coder-6.7B-Instruct. The notebooks check every input against its SHA-256 and save each batch as it
finishes. Each batch has its own fixed seed, so a stopped session resumes without changing the samples. The results
are in `results/real_7b/` (Qwen) and `results/real_7b_deepseek/` (DeepSeek); the paper reports both models.

A first session used an earlier masking processor that leaked up to 2.4% under the masks (kept in
`results/history/real_7b_first_session/`). After the fix, `notebooks/kaggle_7b_rerun_masked.ipynb` re-ran every
masked unit and reused the unmasked ones; `scripts/kaggle_plan.py` refuses masked results made before the fix.
`scripts/certificate_all_n.py` recomputes the Theorem 2 certificate over all generations (see `VERIFICATION.md`).
`scripts/sevenb_stats.py` computes the decoding-time ratios, the confidence intervals and the reject-and-retry
baseline reported in the supplement (`sevenb_stats.json` in each results folder).

The DeepSeek run took two Kaggle sessions: the first ran out of GPU memory after three of the six tasks, and the
second took over its finished units and ran the rest (the notebook in this repository is the second version).

## Known limitations (also stated in the paper)
- Beyond the character-level proxy and random models, two pretrained 7B code models were run, with one sampling seed per unit.
- TLC and `modelcheck.py` both observe the log through the two booleans the invariants read (a `VIEW` in TLC); the model is small (four names, four channels).
- The gate checks that a PEP 740 provenance statement names the pinned digest; it does not verify the Sigstore signature chain.
- Game constants without public data (squat lifetime, cost ratio, defender weights) are assumptions and are swept.
- Live PyPI measurements (gate timings, attestation coverage, installability of reported names) depend on the day they are run.

## Licence and citation
Code, scripts, notebooks, the TLA+ specification, result files and the trained proxy model: MIT (`LICENSE`).
Third-party data keep their own licences (`data/LICENSES.md`). To cite, use `CITATION.cff` or the Zenodo record.
