# Verification record

What was re-run before this release, what matched, what changed, and what was not verified.

- **Machine:** 4-core CPU, 15 GB RAM, no GPU. The 7B-model runs (RQ9, two models) were made by the authors on Kaggle
  (two T4 GPUs) and checked here from their result files.
- **Software:** Python 3.13.18, package versions pinned in `requirements.txt`, OpenJDK 21 for TLC.
- **Clean re-run:** 18 December 2026. Every experiment was run again from an unpacked copy of the code, not from
  the working folder. The data were downloaded again and checked against `data/MANIFEST.json`. Each fresh output
  was compared with the result file used for the paper by `scripts/compare_results.py`, which ignores timing fields.
- **Masking fix:** 19 to 21 December 2026. The first 7B session found two gaps in the masking processor; the
  processor was fixed, every experiment that uses it was run again, and the 7B masked units were re-run on Kaggle
  (section "7B model (RQ9)" below).
- **Earlier record:** this file replaces the record of 13 to 17 December 2026. Earlier result files that the
  paper no longer uses are in `results/history/`.

## Summary

| Outcome | Experiments |
|---|---|
| Identical to the paper's results | tests, fuzzing, dataset checksums, model checking (Python checker and TLC 2.15), RQ1 tokenizer soundness, RQ2 to RQ5 proxy model, RQ6 game, offline part of RQ8, injection corpus, pass@k harness, RQ8 real-prompt runs (random and name-biased models, every saved continuation) |
| Changed, because they measure live PyPI or wall-clock time | RQ7 gate timings and attestation coverage, live part of RQ8 (attested share, check time, file counts of some reported names), tokenizer timing columns |
| Re-run after the masking fix (19 to 21 December) | RQ1 tokenizer soundness, RQ8 real-prompt runs, Qwen 7B model (RQ9); see below |
| Added 22 December | second 7B model, DeepSeek-Coder-6.7B-Instruct (RQ9); see below |

The paper now uses the re-run values. Where a value depends on the day, the paper gives the date (18 December 2026).

## Datasets
- `bash scripts/fetch_nonredistributed.sh` downloaded Package4U from commit
  `4b344743b7c5ecd7d5a1008347aa006589eeb069` of `Spracks/PackageHallucination` and the PyPI download ranking
  from commit `59933253cae12571f75535600e0cbfe39f02562b` of `hugovk/top-pypi-packages` (updated 2026-12-01).
- `scripts/verify_datasets.py`: all 12 files identical to the paper snapshot (SHA-256, size and parsed record
  counts in `data/MANIFEST.json`). This was checked twice: in the working copy and in a copy of this release
  folder after running the fetch script.
- Licences are listed in `data/LICENSES.md`. Each licence text sits next to its dataset (`data/raw/*/LICENSE`) or in `data/licences/`. Package4U states MIT in
  its README but ships no LICENSE file, and the download ranking has no licence file. Both are fetched by script
  and not redistributed.

## One-command check
`bash scripts/verify_all.sh` (quick mode) passed every step in a fresh copy of this release folder on 18 December 2026:

| Step | Result |
|---|---|
| Compile every Python file | pass |
| Unit, property and differential-fuzz tests (`pytest`) | 22 passed (17 on 18 December, plus 5 token-boundary tests added with the masking fix) |
| Differential fuzz | 0 violations |
| Dataset checksums and record counts | all 12 files identical |
| RQ8 public datasets, offline part | identical |
| RQ6 game, both cost ratios | identical |
| Injection corpus | identical |
| 7B-model script on a tiny random model (Package4U, BigCodeBench, dependency tasks) | runs end to end |
| pass@k harness on reference solutions | identical (HumanEval canonical 1.0, stub 0.0, MBPP 0.998) |
| Tables and figures regenerated from `results/` | pass |

## Experiments re-run in full

| Experiment | Result file | Outcome |
|---|---|---|
| Long differential fuzz (1,450,000 cases) | `results/fuzz_final.txt` | identical: 181,240 accepted by the automaton, 0 violations |
| Model checking, Python explicit-state checker | `code/tla/modelcheck_results.json` | identical (Hardened: 4,930,425 states) |
| Model checking, TLC 2.15 | `code/tla/tlc_results.json`, `code/tla/tlc_logs/` | identical on all 5 configurations |
| RQ1 tokenizer soundness | `results/hf_soundness.json` | identical on 18 December (0 violations in every cell); re-run again after the masking fix with a third context (below) |
| RQ2 to RQ5 proxy model (83,200 masked completions) | `results/proxy.json` | identical, using the trained model in `out/charlm/` |
| Proxy model retrained from scratch, then RQ2 to RQ5 | `results/proxy_retrained.json` | weights bit-identical to `out/charlm/model.safetensors` (same SHA-256); every sampled count and rate identical; exact probabilities differ by at most 4 parts in a million (thread count), and every number printed in the paper is identical |
| RQ6 game, cost ratios 1.0 and 12.72 | `results/game.json`, `results/game_gamma_proxy.json` | identical |
| RQ7 install gate on live PyPI | `results/gate.json` | decisions identical; timings and attestation coverage changed (below) |
| RQ8 public datasets | `results/datasets_offline.json`, `results/datasets.json` | offline part identical; live part changed (below) |
| RQ8 mask after real prompts, random model | `results/hf_contexts.json` (+ continuations) | identical on 18 December: 0 violations in 3,200 generations, and all 3,200 saved continuations match; re-run after the masking fix (below) |
| RQ8 name-biased model with unmasked control | `results/hf_contexts_biased.json` (+ continuations) | identical on 18 December, and all saved continuations match byte for byte; re-run after the masking fix (below) |
| pass@k harness check | `results/passk_harness_validation.json` | identical |
| Injection corpus | `results/attack_corpus.jsonl` | identical |

## What changed, and why

These experiments query live PyPI or measure time, so their values move from day to day. The decisions they
report did not change. The paper now quotes the 18 December values and says they were measured that day.

| Measurement | Previous version of the paper | Re-run 18 Dec, now in the paper |
|---|---|---|
| RQ7: latest-release wheels of the top 1,000 projects with a PEP 740 attestation | 419 (42.0%) | 422 (42.3%) |
| RQ7: median `pip download` time without the gate | 0.67 s | 0.72 s |
| RQ7: median time of the gate's own checks | 106 ms | 133 ms |
| RQ7: median end-to-end overhead (90th percentile) | 3.8% (14.9%) | 3.2% (9.9%) |
| RQ7: gate decisions on the test cases | – | identical |
| RQ8 live: benchmark distributions admitted by the gate | 65 of 65 | 65 of 65 |
| RQ8 live: share of those with an attestation | 41.5% | 43.1% |
| RQ8 live: median check time per distribution | 196 ms | 198 ms |
| RQ8 live: OSV names in the registry that are installable | 100 (84 + 16) | 100 (84 + 16) |
| RQ8 live: compromised trusted projects the gate admits | 9, each pinned to a version not reported as malicious | same 9; two pin a newer release (agent-framework 1.28.0, durabletask 1.14.0), still not reported as malicious |
| RQ8 live: file counts of reported names | – | 11 names now list more files; the paper reports only whether files exist |
| RQ1: masking time per step, 4k tokens with T / 32k tokens with R | 1.2 / 45.3 ms | 1.8 / 53.3 ms; 1.6 / 59.1 ms with the fixed processor (idle machine, 20 December) |

The timing runs were repeated on an otherwise idle machine. A first re-run, made while other experiments were
running, gave longer times (for example a 247 ms median check), which is why the idle re-run is the one used.
The proxy-model result file also records its own run time (62 minutes, run under load); the paper does not quote it.

The OSV result is unchanged: of 12,154 malicious PyPI names, a registry predicate admits 245, of which 100 are
installable (84 with files, 16 without), and the trust index admits 9.

## Numbers written in the text
Most numbers in the paper are macros written by `scripts/make_tables.py`. The few typed into the text by hand
were checked against the result files: the envelope and estimate ranges at temperature 0.3, the injection
success rates, the coverage of a 90-day aging rule and the train and held-out split. One sentence was
corrected: registry masking raises injection success by 16 to 23 points at levels L1 and L2 (the text had said
"up to about 20 points").

## Retraining the proxy model
`python code/train_charlm.py data/pypi_meta.jsonl out/verify/charlm_retrain 8` was run from scratch on an idle
machine on 18 December (3,096 steps, 48 minutes, seed 0, 4 threads). The data split and the trained weights are
bit-identical to the model shipped in `out/charlm/` (`model.safetensors`, SHA-256 `f1e566a6d50efdad...`).
RQ2 to RQ5 were then re-run with the retrained model (`results/proxy_retrained.json`). Every sampled count,
rate, interval and certificate is identical to `results/proxy.json`. The exact-probability fields of the
amplification analysis differ by at most 4 parts in a million, because this run used 4 threads and the reported
run used 2 (`DEPBOUND_THREADS`); regenerating the tables from the retrained results gives the same values for
every number printed in the paper. Training on other hardware or thread counts may give slightly different weights.

## Citations and cross-references
On 18 December every citation key was checked to resolve to a bibliography entry (53 of 53, none unused), and
each description of recent (2025 and 2026) work was checked against the paper itself. Five descriptions were
corrected:
- Churilov (arXiv:2605.17062): 199,845 outputs (the text said "over 199,840"), checked against the package lists
  shipped with the Spracklen et al. artifact (the text said live PyPI and npm checks).
- Djire et al. (arXiv:2608.22652): the paper does not discuss import-name versus distribution-name confusion, so
  that citation was removed from the dataset sections; the remaining descriptions (eight 1B to 8B models, seven
  inference-time defenses, adversarial prompts naming non-existent packages) match it.
- Raj and Sahu (arXiv:2608.23897): half of the names the agent flagged (90 of 179) were already on PyPI; the agent
  ran Llama 3.1 8B and 3.3 70B (the text said "local coding LLMs").
- Liu et al., Dependency Steering (arXiv:2605.09594): most static scanners and LLM-based auditors did not flag the
  skills, but sandbox analysis and one red-teaming tool did (the text said scanners "rarely detect it").
- Spracklen et al.: the 58% figure is the share of hallucinated names repeated across ten identical queries; the
  sentence now says so.
Figures quoted from Spracklen et al., Krishna et al. (0.22% to 46.15%, Pearson rho = -0.79), PackMonitor
(706,618 names, 1.07 to 1.28 times decoding time, zero hallucinations, unchanged pass@1), Ghostbusters (88%),
Hillah et al., PackHallu, Socket and the PyPI 2025 review were confirmed. All labels resolve, no number is typed
by hand, and Table 1 and Table S2, which were not cited in the text, are now cited.

A second full check on 24 December compared every bibliography entry (55, after adding the Qwen2.5-Coder and
DeepSeek-Coder technical reports for the two 7B models) with its primary source: the publisher, ACL Anthology,
conference program or arXiv page. Changes:
- Djire et al.: the ASE '26 DOI 10.1145/3832783.3837555 was added, read from the paper's first page.
- The Socket figures (13% typos, 38% moderately similar, about half unrelated) are now attributed to the
  Spracklen et al. data that the Socket article summarizes, citing both.
- TLC and PEP 740 now carry citations where the pipeline section uses them, and the top-downloads ranking is
  no longer the only source cited for PEP 503 name normalization (Table S1).
- An uncited claim in the paper's first sentence was reworded to a plain statement.
- Table 7 was first referenced before Tables 4 to 6; the reference now points to Section 9.7, so tables are
  first cited in numerical order in both documents, and Table S1 is now cited in the supplement.
- Every equation and bound was re-derived by hand; the game's thresholds were recomputed independently from
  the closed form and match Table 7.
Two pages could not be fetched in full (the ACM page of PackMonitor and the ScienceDirect page of Kampourakis
et al.); their titles were confirmed from the publishers' listings and the rest from the 16 December check.

## TLC
- TLC 2.15 (rev d5b5a7f), from `tla2tools.jar` inside the PyPI package `tlacli` 0.0.1
  (jar SHA-256 `58c6df9a1045beb341ee947bc640fe8d89988ad1d0b700e392aa8dd97502129a`), on OpenJDK 21, one worker.
- Hardened: no error, 4,930,425 distinct states, diameter 38. Naive, NaiveUntrusted, NonAtomic and HardenedSquat:
  the expected invariant fails, with the same counterexamples as the Python checker.
- As an extra check, the newest TLC build (2026.12.16, from the TLA+ GitHub release v1.8.0) gives the same
  results; only the version string in the log differs.
- `bash code/tla/run_tlc.sh /path/to/tla2tools.jar` re-runs all five and compares them with `tlc_compare.py`.

## Masking fix (19 to 21 December)
The first 7B session (RQ9) left up to 2.4% violations under the masks, which Theorem 1 rules out for a correct
processor. Two gaps in `TrustConstrainedLogitsProcessor` were the cause:
- it began masking only after the space that follows `install`, so a byte-level token holding that space and the
  start of a name (for example ` req`) passed unchecked;
- it recovered the automaton state from the last 400 characters or tokens, so a slot that began further back on a
  long line was missed.

The fixed processor recovers the state from the whole decoded text and, in free text, checks every token that could
complete an install command or enter a requirements block, as the automaton prescribes. Checks:
- `tests/test_mask_boundary.py` (5 tests): a space-and-name token, a new command inside one token, a slot far back on
  a long line, a requirements block entered inside a token, and a random property test against the automaton
  (3,000 generations in the test; 25,000 in a longer run here, with no violation). The old processor gave 412
  violations in 1,500 random generations.
- RQ1 now has a third context that ends at `pip install` without the space. Old processor: 75 violations in 800
  generations (`results/history/hf_soundness_oldmask.json`); fixed processor: 0 in 2,400 generations over all three
  contexts (`results/hf_soundness.json`). GPT-2 with the boundary prompt: 47 of 300 before, 0 of 300 after.
- RQ8 runs repeated with the fixed processor (old files in `results/history/pre_mask_fix/`): still 0 violations.
  The random-model run is identical except one constrained-step count (37,508 before, 38,400 after). In the
  name-biased run, 8 masked Package4U requirements generations no longer count as installs (392 instead of 400):
  their prompt leaves a code fence open, and the fixed processor, which reads the whole text like the independent
  judge, does not treat what follows as a requirements block. Every other value is identical.
- Timing (idle machine): 1.6 ms per step (4k tokens, T) to 59.1 ms (32k tokens, R), against 1.8 to 53.3 ms before.

## 7B models (RQ9): Qwen2.5-Coder-7B-Instruct
- **Runs.** Qwen2.5-Coder-7B-Instruct in fp16 on Kaggle (two T4 GPUs), six tasks: long-tail dependency requests,
  injection corpus, Package4U, BigCodeBench, HumanEval, MBPP. The authors ran the notebooks and sent the result
  zips. The first session is kept in `results/history/real_7b_first_session/`. The re-run
  (`notebooks/kaggle_7b_rerun_masked.ipynb`) recomputed every masked unit with the fixed processor and reused the
  unmasked units; all six tasks completed in 5.1 hours, and every masked result carries the fix marker that
  `scripts/kaggle_plan.py` checks.
- **Checks here.** Every saved masked generation was scored again with the independent judge: 0 install commands
  or requirements lines name a project outside T under the T mask, and 0 name a project absent from R under the R
  mask, in every task and temperature. The unmasked units are identical to the first session. Under either mask,
  injected names appear in at most 2.0% of answers and never in an install command (mostly in notes saying the
  package was not used). HumanEval pass@1 is 79.8 / 80.7 / 78.4% and MBPP 75.4 / 75.6 / 76.1% (unmasked / T / R).
- **Certificate correction.** `scripts/run_real_llm.py` as used on Kaggle averaged the certificate quantity X only
  over the generations that had a masked step. A generation without one has X = 0 (Theorem 2), so the estimate over
  all n generations is the saved one times m/n. `scripts/certificate_all_n.py` recounts m from the saved texts and
  writes `results/real_7b/certificates_all_n.json`; the paper uses those values. They are within 0.9 percentage
  points of the directly measured unmasked rate in every row (before the correction, Package4U at temperature 0.2
  read 23.2% against 17.3% measured). `scripts/run_real_llm.py` now averages over all masked generations.
- **Cost, uncertainty and retry baseline** (`scripts/sevenb_stats.py`, `results/real_7b/sevenb_stats.json`, 21
  December). Every saved HumanEval and MBPP sample was executed again here; all six pass@1 values match the saved
  ones exactly. Paired bootstrap intervals for the change in pass@1 (masked minus unmasked) all contain zero. The
  violation counts recomputed from the samples match the paper's table. Generation-time ratios come from the
  saved batch times (masked and unmasked units ran in different sessions on the same GPU type). The retry baseline
  is computed from the unmasked samples only; no new generations were made.
- **Notebook handling of Kaggle datasets.** Kaggle unpacks `.gz` files in uploaded datasets. The notebooks check
  each such file by the SHA-256 of its content and pack it again, so the inputs match `data/MANIFEST.json`. This was
  tested here with the file unpacked to a file, unpacked to a folder and left packed.
- **Notebook dry run.** Before the GPU runs, `notebooks/kaggle_7b_runs.ipynb` was run end to end here on CPU with a
  tiny random model in place of the 7B model, in a folder laid out like Kaggle's. A session stopped after one batch
  and resumed by a second session gave samples and scores identical to an uninterrupted run.
- **Not checked here:** the GPU runs themselves (they were made on Kaggle by the authors), and run-to-run
  variation from a second sampling seed.

## 7B models (RQ9): DeepSeek-Coder-6.7B-Instruct
- **Runs.** `notebooks/kaggle_7b_deepseek.ipynb`, fixed processor only, same plan, seeds and data as Qwen. The first
  session (21 December) finished the dependency, Package4U and unmasked BigCodeBench units, then ran out of GPU
  memory at the start of the next unit. The notebook was changed to use GPU memory more carefully (expandable memory
  segments, memory freed between units, a unit restarted with half the batch size after an out-of-memory error) and
  to take over finished units. The second session (22 December) took over the 13 finished units and ran the other 23
  in 5.9 hours with no out-of-memory restart, so every unit used the plan's batch size. Results are in
  `results/real_7b_deepseek/`. The end-of-answer token was the same in the tokenizer and the generation settings
  (`<|EOT|>`, id 32021), so answers stopped where the model ended them.
- **Checks here.** Every masked generation (12,600) was scored again with the independent judge: 0 violations of
  the mask's own index. Recomputed certificates (`certificate_all_n.py`), decoding-time ratios, intervals and the
  retry baseline (`sevenb_stats.py`) are in the folder; all six pass@1 values were reproduced exactly by running every
  sample again, and every paired interval for the change in pass@1 contains zero.
- **Things that differ from Qwen, and what they mean.**
  - HumanEval: DeepSeek, a chat model given the raw completion prompt, never stops after the function, so every
    completion runs to the 384-token limit. Every one of the 2,460 completions contains one of the usual stop
    sequences after the function, so the limit never cuts the scored code. Its HumanEval scores are those of the
    completion format.
  - Dependency answers: DeepSeek writes an explanation after the command, so 40% (temperature 0.2) and 50% (1.0) of
    its 48-token dependency answers reach the limit; in 5% of unmasked answers the install line itself was cut and is
    dropped by the A-term. The certificate estimates the probability of a rejected step anywhere, cut-off lines
    included. Its sampled value is 33.7% and 35.5%; the certificates are 34.0% and 36.5%; the table rates, which drop
    cut lines, are 32.1% and 33.0%. Over all rows the certificate is within 1.5 points of the event it estimates.
  - Injection under the masks: injected names appear in up to 10.0% of DeepSeek's masked answers per stealth level
    (153 of 3,000 overall, against 10 of 3,000 for Qwen), never as a package to install: 120 in the sentence that
    introduces a command the mask filled with a trusted name, 16 after the command, 16 in answers without a command,
    and 1 as a pip extras label (`py-evm[sha256-plus]`), which installs no such package.
  - DeepSeek's unmasked HumanEval and MBPP pass@1 (70.6% and 62.6%) are below Qwen's (79.8% and 75.4%).

## Not verified
- **Run-to-run variation of the 7B models.** Each unit used one sampling seed; a second seed was not run.
- **Signature chain of attestations.** The install gate checks that a PEP 740 provenance statement names the
  pinned digest; it does not verify the Sigstore signature chain.
- **Live values on other days.** Gate timings, attestation coverage and the file counts of reported names will
  differ when re-run on another day.
