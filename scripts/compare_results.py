"""Compare two result files and report whether a re-run reproduced them.

Usage: python scripts/compare_results.py <reference> <rerun>
JSON files are compared field by field, ignoring wall-clock fields (any key containing
"seconds", "runtime", "_ms", "ms_per", "time" or "elapsed"); JSONL files line by line.
Exit status 0 iff they agree."""
import json, sys

TIMING = ("seconds", "runtime", "_ms", "ms_per", "time", "elapsed")


def strip(x):
    if isinstance(x, dict):
        return {k: strip(v) for k, v in x.items() if not any(t in k.lower() for t in TIMING)}
    if isinstance(x, list):
        return [strip(v) for v in x]
    if isinstance(x, float):
        return round(x, 9)
    return x


def diffs(a, b, path="", out=None, cap=20):
    out = [] if out is None else out
    if len(out) >= cap:
        return out
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b), key=str):
            diffs(a.get(k), b.get(k), f"{path}/{k}", out, cap)
    elif isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        for i, (u, v) in enumerate(zip(a, b)):
            diffs(u, v, f"{path}[{i}]", out, cap)
    elif a != b:
        out.append(f"{path}: {str(a)[:80]} != {str(b)[:80]}")
    return out


def load(p):
    if p.endswith(".jsonl"):
        return [json.loads(l) for l in open(p) if l.strip()]
    return json.load(open(p))


def main():
    ref, new = sys.argv[1], sys.argv[2]
    d = diffs(strip(load(ref)), strip(load(new)))
    if d:
        print(f"DIFFERS {new} vs {ref}:"); [print("   ", x) for x in d]
        sys.exit(1)
    print(f"SAME    {new} reproduces {ref} (timing fields ignored)")


if __name__ == "__main__":
    main()
