#!/usr/bin/env bash
# Download the four public datasets (and the registry snapshot inputs) used in the paper.
# Run from the repository root:  bash scripts/fetch_datasets.sh
# Sources are the publishers' own release locations. Downloads go to data/ (registry inputs) and data/raw/.
set -euo pipefail
mkdir -p data/raw/package4u data/raw/bigcodebench data/raw/ds1000 data/raw/osv

# D1 Package4U prompts (Spracklen et al., USENIX Security 2025), pinned to the commit the paper used. The repository README states an MIT licence.
for f in LLM_AT LLM_LY SO_AT SO_LY; do
  curl -fsSL -o "data/raw/package4u/$f.json" \
    "https://raw.githubusercontent.com/Spracks/PackageHallucination/4b344743b7c5ecd7d5a1008347aa006589eeb069/Data/Python/$f.json"
done

# D2 BigCodeBench v0.1.0 (Apache-2.0) and DS-1000 (CC BY-SA 4.0)
curl -fsSL -o data/raw/bigcodebench/BigCodeBench.jsonl.gz \
  "https://github.com/bigcode-project/bigcodebench-annotation/releases/download/v0.1.0/BigCodeBench.jsonl.gz"
curl -fsSL -o data/raw/ds1000/ds1000.jsonl.gz \
  "https://raw.githubusercontent.com/xlang-ai/DS-1000/main/data/ds1000.jsonl.gz"

# D3 OpenSSF Malicious Packages, PyPI part of the OSV export (Apache-2.0). MAL-* records are the malicious ones.
curl -fsSL -o data/raw/osv/PyPI_all.zip "https://osv-vulnerabilities.storage.googleapis.com/PyPI/all.zip"

# D4 PyPI registry: Simple API project list, top-15k downloads (hugovk/top-pypi-packages), per-project metadata
curl -fsSL -H "Accept: application/vnd.pypi.simple.v1+json" -o data/pypi_simple.json "https://pypi.org/simple/"
curl -fsSL -o data/top-pypi.json \
  "https://raw.githubusercontent.com/hugovk/top-pypi-packages/59933253cae12571f75535600e0cbfe39f02562b/top-pypi-packages.min.json"
python3 code/fetch_pypi_meta.py data/top-pypi.json data/pypi_meta.jsonl

# Utility benchmarks for the pass@k harness
curl -fsSL -o data/HumanEval.jsonl.gz "https://raw.githubusercontent.com/openai/human-eval/master/data/HumanEval.jsonl.gz"
curl -fsSL -o data/mbpp.jsonl "https://raw.githubusercontent.com/google-research/google-research/master/mbpp/mbpp.jsonl"

echo "Done. Note: the registry files change daily; the paper used snapshots of 2026-12-01 (downloads) and 2026-12-12 (index, metadata, OSV)."
