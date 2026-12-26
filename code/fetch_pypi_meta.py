"""Fetch PyPI JSON metadata (summary, first-upload time, release count) for the
top-N most-downloaded projects. Output: data/pypi_meta.jsonl
Usage: python fetch_pypi_meta.py data/top-pypi.json data/pypi_meta.jsonl [N]"""
import json, sys, time, urllib.request, concurrent.futures as cf

def fetch(name):
    url = f"https://pypi.org/pypi/{name}/json"
    for attempt in range(3):
        try:
            with urllib.request.urlopen(url, timeout=30) as r:
                d = json.load(r)
            info = d.get("info", {})
            times = [f["upload_time_iso_8601"] for files in d.get("releases", {}).values()
                     for f in files if f.get("upload_time_iso_8601")]
            return {"name": name, "summary": (info.get("summary") or "").strip(),
                    "keywords": (info.get("keywords") or "")[:200],
                    "first_upload": min(times) if times else None,
                    "last_upload": max(times) if times else None,
                    "n_releases": len(d.get("releases", {}))}
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return {"name": name, "missing": True}
            time.sleep(2 ** attempt)
        except Exception:
            time.sleep(2 ** attempt)
    return {"name": name, "error": True}

if __name__ == "__main__":
    top, out = sys.argv[1], sys.argv[2]
    n = int(sys.argv[3]) if len(sys.argv) > 3 else 15000
    rows = json.load(open(top))["rows"][:n]
    names = [r["project"] for r in rows]
    t0 = time.time()
    with open(out, "w") as f, cf.ThreadPoolExecutor(16) as ex:
        for i, rec in enumerate(ex.map(fetch, names)):
            f.write(json.dumps(rec) + "\n")
            if i % 1000 == 0:
                print(i, round(time.time() - t0, 1), flush=True)
    print("done", round(time.time() - t0, 1))
