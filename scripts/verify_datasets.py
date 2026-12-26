"""Verify the datasets used in the paper: presence, SHA-256, size and record counts.

Usage (from the repository root):
    python scripts/verify_datasets.py                 # check data/ against data/MANIFEST.json
    python scripts/verify_datasets.py --write         # (re)write data/MANIFEST.json from data/

Frozen releases (BigCodeBench v0.1.0, DS-1000, Package4U, HumanEval, MBPP) must match the
manifest byte for byte. Living sources (PyPI Simple API, PyPI download ranking, PyPI metadata,
the OSV malicious-package export) change daily; for them a checksum mismatch is reported as
"newer snapshot", and the record counts are printed so that the paper's numbers can be redone
on the new snapshot. The exit status is non-zero only if a file is missing, unreadable, or a
frozen release differs.
"""
import argparse, gzip, hashlib, io, json, os, sys, zipfile

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA = os.path.join(ROOT, "data")

# path, dataset id, frozen?, source, licence
FILES = [
    ("raw/package4u/LLM_AT.json", "D1 Package4U", True,
     "https://raw.githubusercontent.com/Spracks/PackageHallucination/4b344743b7c5ecd7d5a1008347aa006589eeb069/Data/Python/LLM_AT.json",
     "MIT (stated in the repository README; no LICENSE file): fetched by script, not redistributed"),
    ("raw/package4u/LLM_LY.json", "D1 Package4U", True,
     "https://raw.githubusercontent.com/Spracks/PackageHallucination/4b344743b7c5ecd7d5a1008347aa006589eeb069/Data/Python/LLM_LY.json", "as above"),
    ("raw/package4u/SO_AT.json", "D1 Package4U", True,
     "https://raw.githubusercontent.com/Spracks/PackageHallucination/4b344743b7c5ecd7d5a1008347aa006589eeb069/Data/Python/SO_AT.json", "as above"),
    ("raw/package4u/SO_LY.json", "D1 Package4U", True,
     "https://raw.githubusercontent.com/Spracks/PackageHallucination/4b344743b7c5ecd7d5a1008347aa006589eeb069/Data/Python/SO_LY.json", "as above"),
    ("raw/bigcodebench/BigCodeBench.jsonl.gz", "D2 BigCodeBench v0.1.0", True,
     "https://github.com/bigcode-project/bigcodebench-annotation/releases/download/v0.1.0/BigCodeBench.jsonl.gz",
     "Apache-2.0"),
    ("raw/ds1000/ds1000.jsonl.gz", "D2 DS-1000", True,
     "https://raw.githubusercontent.com/xlang-ai/DS-1000/main/data/ds1000.jsonl.gz", "CC BY-SA 4.0"),
    ("raw/osv/PyPI_all.zip", "D3 OpenSSF Malicious Packages (OSV PyPI export)", False,
     "https://osv-vulnerabilities.storage.googleapis.com/PyPI/all.zip", "Apache-2.0 (ossf/malicious-packages)"),
    ("pypi_simple.json", "D4 PyPI Simple API snapshot", False, "https://pypi.org/simple/ (JSON, API 1.x)",
     "PyPI public API data"),
    ("top-pypi.json", "D4 PyPI top-15k by downloads", False,
     "https://raw.githubusercontent.com/hugovk/top-pypi-packages/59933253cae12571f75535600e0cbfe39f02562b/top-pypi-packages.min.json",
     "no LICENSE file: fetched by script, not redistributed"),
    ("pypi_meta.jsonl", "D4 PyPI JSON metadata of the top-15k", False,
     "https://pypi.org/pypi/<name>/json via code/fetch_pypi_meta.py", "PyPI public API data"),
    ("HumanEval.jsonl.gz", "pass@k harness: HumanEval", True,
     "https://raw.githubusercontent.com/openai/human-eval/master/data/HumanEval.jsonl.gz", "MIT"),
    ("mbpp.jsonl", "pass@k harness: MBPP", True,
     "https://raw.githubusercontent.com/google-research/google-research/master/mbpp/mbpp.jsonl",
     "google-research repository (Apache-2.0)"),
]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _jsonl_lines(fh):
    return sum(1 for line in fh if line.strip())


def count(rel, path):
    """Number of records, parsed (not just lines), plus any notes."""
    if rel.startswith("raw/package4u/"):
        n = 0
        with open(path, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    json.loads(line); n += 1
        return {"records": n}
    if rel.endswith("BigCodeBench.jsonl.gz") or rel.endswith("ds1000.jsonl.gz") or rel.endswith("HumanEval.jsonl.gz"):
        n = 0
        with gzip.open(path, "rt", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    json.loads(line); n += 1
        return {"records": n}
    if rel == "mbpp.jsonl":
        with open(path, encoding="utf-8") as f:
            return {"records": _jsonl_lines(f)}
    if rel.endswith("PyPI_all.zip"):
        with zipfile.ZipFile(path) as z:
            names = [n for n in z.namelist() if n.endswith(".json")]
            mal = [n for n in names if os.path.basename(n).startswith("MAL-")]
            withdrawn = 0
            for n in mal:
                if json.loads(z.read(n)).get("withdrawn"):
                    withdrawn += 1
        return {"records": len(names), "malicious_MAL": len(mal), "malicious_withdrawn": withdrawn}
    if rel == "pypi_simple.json":
        with open(path, encoding="utf-8") as f:
            d = json.load(f)
        return {"records": len(d["projects"]), "api_version": d.get("meta", {}).get("api-version"),
                "last_serial": d.get("meta", {}).get("_last-serial")}
    if rel == "top-pypi.json":
        with open(path, encoding="utf-8") as f:
            d = json.load(f)
        return {"records": len(d["rows"]), "last_update": d.get("last_update")}
    if rel == "pypi_meta.jsonl":
        n = missing = 0
        with open(path, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    r = json.loads(line); n += 1; missing += bool(r.get("missing"))
        return {"records": n, "missing_on_pypi": missing}
    return {}


def scan():
    out = []
    for rel, ds, frozen, src, lic in FILES:
        p = os.path.join(DATA, rel)
        rec = {"path": "data/" + rel, "dataset": ds, "frozen_release": frozen, "source": src, "licence": lic}
        if not os.path.exists(p):
            rec["status"] = "missing"
        else:
            rec.update({"bytes": os.path.getsize(p), "sha256": sha256(p)})
            try:
                rec.update(count(rel, p))
            except Exception as e:                       # unreadable or corrupt file
                rec["status"] = f"unreadable: {type(e).__name__}: {e}"
        out.append(rec)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true", help="write data/MANIFEST.json from the files present")
    ap.add_argument("--manifest", default=os.path.join(DATA, "MANIFEST.json"))
    a = ap.parse_args()
    cur = scan()
    if a.write:
        bad = [r for r in cur if "status" in r]
        if bad:
            sys.exit(f"cannot write manifest, problems: {bad}")
        with open(a.manifest, "w") as f:
            json.dump({"note": "SHA-256 and record counts of the data snapshot used in the paper.",
                       "files": cur}, f, indent=1)
        print(f"wrote {a.manifest} ({len(cur)} files)")
        return
    ref = {r["path"]: r for r in json.load(open(a.manifest))["files"]}
    fail = 0
    for r in cur:
        m = ref.get(r["path"], {})
        if "status" in r:
            print(f"FAIL  {r['path']}: {r['status']}"); fail += 1; continue
        same = r["sha256"] == m.get("sha256")
        counts = {k: r[k] for k in r if k in ("records", "malicious_MAL", "malicious_withdrawn", "missing_on_pypi", "last_update")}
        if same:
            print(f"OK    {r['path']}: identical to the paper snapshot {counts}")
        elif r["frozen_release"]:
            print(f"FAIL  {r['path']}: frozen release differs from the paper snapshot {counts}"); fail += 1
        else:
            print(f"NEWER {r['path']}: newer snapshot than the paper {counts}, paper had "
                  f"{ {k: m.get(k) for k in counts} }")
    sys.exit(1 if fail else 0)


if __name__ == "__main__":
    main()
