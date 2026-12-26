"""Write the derived files that let the 7B-model runs work without data/top-pypi.json (which has no licence
and is not redistributed): the trusted index T as a sorted list of names, and the long-tail prompt list.
Usage (from the repository root): python scripts/export_derived.py data [as_of=2026-12-12]"""
import json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "code"))
import run_real_llm as r

ddir = sys.argv[1]; as_of = sys.argv[2] if len(sys.argv) > 2 else r.AS_OF
T, R, meta, top = r.build_sets(ddir, as_of=as_of)
assert top is not None, "needs data/top-pypi.json"
os.makedirs(f"{ddir}/derived", exist_ok=True)
names = sorted(T.names) if hasattr(T, "names") else None
json.dump({"as_of": as_of, "n_trusted": 15000, "min_age_days": 90, "min_releases": 2,
           "source": "top-15k PyPI projects by downloads (hugovk/top-pypi-packages, updated 2026-12-01) filtered with "
                     "PyPI JSON metadata (data/pypi_meta.jsonl); names only",
           "n": len(names), "names": names}, open(f"{ddir}/derived/T15000_asof_{as_of}.json", "w"))
items = r.dep_prompts(meta, top, 1000, 5000)
json.dump({"as_of": as_of, "note": "first 1000 projects ranked 5000 or lower by downloads with a PyPI summary of at least "
           "20 characters, in rank order; summaries from data/pypi_meta.jsonl", "items": items},
          open(f"{ddir}/derived/deps_prompts_rank5000plus.json", "w"))
print("T", len(names), "prompts", len(items))
