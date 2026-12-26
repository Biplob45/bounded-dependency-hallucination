# Data in this repository: sources and licences

The files below are third-party data, copied unchanged from their publishers except where marked derived.
They keep their own licences; the MIT licence of this repository does not apply to them.

| File | Source | Licence |
|---|---|---|
| raw/bigcodebench/BigCodeBench.jsonl.gz | BigCodeBench v0.1.0 release, https://github.com/bigcode-project/bigcodebench-annotation | Apache-2.0 (`raw/bigcodebench/LICENSE`) |
| raw/ds1000/ds1000.jsonl.gz | DS-1000 (Lai et al., ICML 2023), https://github.com/xlang-ai/DS-1000 | CC BY-SA 4.0 (`raw/ds1000/LICENSE`); unchanged copy, attribution to the DS-1000 authors |
| raw/osv/PyPI_all.zip | OSV export of the OpenSSF Malicious Packages corpus for PyPI, https://osv-vulnerabilities.storage.googleapis.com/PyPI/all.zip, snapshot of 12 Dec 2026 (https://github.com/ossf/malicious-packages) | Apache-2.0 (`raw/osv/LICENSE`) |
| pypi_simple.json | PyPI Simple API (JSON, API 1.4), https://pypi.org/simple/, snapshot of 12 Dec 2026 | public PyPI index data |
| pypi_meta.jsonl | PyPI JSON API, https://pypi.org/pypi/<name>/json, for the top-15k projects, 12 Dec 2026 | public PyPI metadata |
| derived/T15000_asof_2026-12-12.json | names of the trusted index T, computed by `scripts/export_derived.py` from the top-15k download ranking and `pypi_meta.jsonl` | derived list of project names (the ranking file itself is not included) |
| derived/deps_prompts_rank5000plus.json | project names ranked 5000 and below with their PyPI summaries, from the same inputs | derived; summaries are PyPI metadata |
| HumanEval.jsonl.gz | OpenAI HumanEval, https://github.com/openai/human-eval | MIT, Copyright (c) OpenAI (`licences/HumanEval_LICENSE.txt`) |
| mbpp.jsonl | Google Research MBPP, https://github.com/google-research/google-research/tree/master/mbpp | Apache-2.0, licence of the google-research repository (`licences/google-research_LICENSE.txt`); the MBPP README names no other |

Not included (no licence file from their owners), downloaded by `scripts/fetch_nonredistributed.sh` at the exact
versions used and checked against `MANIFEST.json`:

| File | Source |
|---|---|
| raw/package4u/{LLM_AT,LLM_LY,SO_AT,SO_LY}.json | Package4U (Spracklen et al., USENIX Security 2025), https://github.com/Spracks/PackageHallucination, commit 4b344743b7c5ecd7d5a1008347aa006589eeb069; its README states MIT but the repository has no LICENSE file |
| top-pypi.json | hugovk/top-pypi-packages, update of 2026-12-01, commit 59933253cae12571f75535600e0cbfe39f02562b; no licence file |
