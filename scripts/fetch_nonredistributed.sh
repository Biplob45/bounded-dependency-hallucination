#!/usr/bin/env bash
# Download the two inputs that this archive does not redistribute, at the exact versions the paper used,
# and check them against data/MANIFEST.json.  Run from the repository root:
#   bash scripts/fetch_nonredistributed.sh
# - Package4U prompts (Spracklen et al., USENIX Security 2025): the repository README states an MIT licence
#   but ships no LICENSE file, so the files are fetched from the authors' repository (commit 4b34474).
# - Top-15k PyPI projects by downloads (hugovk/top-pypi-packages, update of 2026-12-01, commit 5993325):
#   the repository has no licence file.
set -euo pipefail
P4U=https://raw.githubusercontent.com/Spracks/PackageHallucination/4b344743b7c5ecd7d5a1008347aa006589eeb069/Data/Python
TOP=https://raw.githubusercontent.com/hugovk/top-pypi-packages/59933253cae12571f75535600e0cbfe39f02562b/top-pypi-packages.min.json
mkdir -p data/raw/package4u
for f in LLM_AT LLM_LY SO_AT SO_LY; do
  curl -fsSL -o "data/raw/package4u/$f.json" "$P4U/$f.json"
done
curl -fsSL -o data/top-pypi.json "$TOP"
python3 scripts/verify_datasets.py
