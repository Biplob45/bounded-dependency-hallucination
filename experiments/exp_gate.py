"""Install-gate overhead and PEP 740 attestation coverage on live PyPI (paper Sec. VIII-E).
Usage: python exp_gate.py <data dir> <results.json> [n_overhead] [n_attest]"""
import concurrent.futures as cf, datetime, json, os, statistics, subprocess, sys, tempfile, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "code"))
from depbound.names import NameIndex
from depbound.gate import TrustGate, _get_json

def main():
    ddir, outp = sys.argv[1], sys.argv[2]
    n_over = int(sys.argv[3]) if len(sys.argv) > 3 else 30
    n_att = int(sys.argv[4]) if len(sys.argv) > 4 else 1000
    top = json.load(open(f"{ddir}/top-pypi.json"))["rows"]
    meta = {m["name"]: m for m in map(json.loads, open(f"{ddir}/pypi_meta.jsonl")) if not m.get("missing")}
    now = datetime.datetime(2026, 12, 12, tzinfo=datetime.timezone.utc)
    def ok(m):
        if not m.get("first_upload"): return False
        return (now - datetime.datetime.fromisoformat(m["first_upload"].replace("Z", "+00:00"))).days >= 90 and m.get("n_releases", 0) >= 2
    T = NameIndex([r["project"] for r in top if r["project"] in meta and ok(meta[r["project"]])])
    gate = TrustGate(T)
    res = {"T_size": len(T)}

    # (a) decisions on adversarial / malformed requests (no network needed for most)
    probes = ["huggingface-cli", "reqeusts", "numpyy", "git+https://example.org/x.git", "https://example.org/x.whl",
              "./local.whl", "numpy @ https://example.org/numpy.whl", "requests", "Requests", "scikit_learn"]
    res["decisions"] = {p: (lambda d: {"allowed": d.allowed, "reason": d.reason})(gate.check(p)) for p in probes}

    # (b) overhead: baseline 'pip download --no-deps' vs gate.check + hash-pinned download
    cands = [r["project"] for r in top[:300] if T.is_name(r["project"])]
    rows = []
    for name in cands:
        if len(rows) >= n_over: break
        dec = gate.check(name)
        if not dec.allowed or not dec.filename.endswith(".whl") or "none-any" not in dec.filename:
            continue
        rep = []
        for trial in range(3):
            with tempfile.TemporaryDirectory() as d:
                t = time.perf_counter()
                r = subprocess.run([sys.executable, "-m", "pip", "download", "--no-deps", "--no-cache-dir", "-q",
                                    "--only-binary=:all:", "-d", d, f"{name}=={dec.version}"], capture_output=True)
                base = time.perf_counter() - t
            with tempfile.TemporaryDirectory() as d:
                t = time.perf_counter()
                dec2, inst = gate.install(f"{name}=={dec.version}", d)
                gated = time.perf_counter() - t
            if r.returncode == 0 and inst and inst["returncode"] == 0:
                rep.append((base, gated, dec2.timings["total_s"]))
        if rep:
            b = statistics.median(x[0] for x in rep); g = statistics.median(x[1] for x in rep)
            c = statistics.median(x[2] for x in rep)
            rows.append(dict(name=name, version=dec.version, attested=dec.attested, baseline_s=b, gated_s=g,
                             check_s=c, overhead_pct=100 * (g - b) / b))
            print(rows[-1], flush=True)
    res["overhead"] = rows
    if rows:
        res["overhead_summary"] = {"n": len(rows),
                                   "median_baseline_s": statistics.median(r["baseline_s"] for r in rows),
                                   "median_check_s": statistics.median(r["check_s"] for r in rows),
                                   "median_overhead_pct": statistics.median(r["overhead_pct"] for r in rows),
                                   "p90_overhead_pct": sorted(r["overhead_pct"] for r in rows)[int(0.9 * len(rows)) - 1]}

    # (c) attestation coverage of the latest release, top-n_att projects by downloads
    names = [r["project"] for r in top[:n_att]]
    def att(name):
        try:
            d = gate.check(name)
            return name, d.allowed, d.attested
        except Exception:
            return name, None, None
    with cf.ThreadPoolExecutor(12) as ex:
        out = list(ex.map(att, names))
    valid = [o for o in out if o[1]]
    res["attestation_coverage"] = {"n_checked": len(valid), "n_attested": sum(1 for o in valid if o[2]),
                                   "share": sum(1 for o in valid if o[2]) / max(1, len(valid))}
    for k in [100, 1000]:
        sub = [o for o in out[:k] if o[1]]
        res["attestation_coverage"][f"share_top{k}"] = sum(1 for o in sub if o[2]) / max(1, len(sub))
    json.dump(res, open(outp, "w"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "overhead"}, indent=1))

if __name__ == "__main__":
    main()
