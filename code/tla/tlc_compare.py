"""Compare TLC logs with the Python checker's results.

usage: python tlc_compare.py tlc_logs/ modelcheck_results.json tlc_results.json

For a property that holds, the verdict, the number of distinct states and the depth
must agree (TLC counts the depth in states, the Python checker in transitions).  For a
violated property, the invariant, the sequence of actions in the counterexample and the
name and channel of the offending install must agree.  Exits 1 on any difference.
"""
import json, re, sys

def parse(path):
    txt = open(path).read()
    out = {"version": (re.search(r"TLC2 Version (\S+)", txt) or [None, None])[1]}
    m = re.search(r"Invariant (\w+) is violated", txt)
    if m:
        out["result"], out["invariant"] = "VIOLATED", m.group(1)
        steps = re.findall(r"^State \d+: <(\w+)", txt, re.M)
        out["actions"] = steps[1:]
        last = re.split(r"^State \d+: ", txt, flags=re.M)[-1]
        recs = []
        for body in re.findall(r"\[([^\]]*)\]", last):
            f = dict(re.findall(r'(\w+) \|-> "?(\w+)"?', body))
            if "viaGate" in f:
                recs.append((f["name"], f["chan"], f["viaGate"], f["trustedAtInstall"]))
        bad = [r for r in recs if not (r[2] == "TRUE" and r[3] == "TRUE")]
        inst = re.search(r"installed = \{([^}]*)\}", last)
        out["bad_records"] = [list(r) for r in bad]
        out["installed"] = sorted(re.findall(r'"(\w+)"', inst.group(1))) if inst else []
    elif "No error has been found" in txt:
        out["result"] = "HOLDS"
    else:
        out["result"] = "INCOMPLETE"
    m = re.search(r"([\d,]+) distinct states found, 0 states left", txt)
    out["distinct_states"] = int(m.group(1).replace(",", "")) if m else None
    m = re.search(r"depth of the complete state graph search is (\d+)", txt)
    out["depth_states"] = int(m.group(1)) if m else None
    m = re.search(r"Finished in (.+?) at", txt)
    out["time"] = m.group(1) if m else None
    return out

def main(logdir, mcpath, outpath):
    mc = {r["config"]: r for r in json.load(open(mcpath))}
    res, ok = [], True
    for name, py in mc.items():
        t = parse(f"{logdir}/{name}.log")
        diffs = []
        if t["result"] != py["result"]:
            diffs.append(f"verdict {t['result']} vs {py['result']}")
        elif py["result"] == "HOLDS":
            if t["distinct_states"] != py["states"]:
                diffs.append(f"states {t['distinct_states']} vs {py['states']}")
            if t["depth_states"] != py["diameter"] + 1:
                diffs.append(f"depth {t['depth_states']} states vs diameter {py['diameter']}")
        else:
            if t["invariant"] != py["invariant"]:
                diffs.append(f"invariant {t['invariant']} vs {py['invariant']}")
            pyacts = [s.split()[0] for s in py["trace"][1:]]
            if t["actions"] != pyacts:
                diffs.append(f"trace {t['actions']} vs {pyacts}")
            m = re.match(r"\w+ \('(\w+)', '(\w+)'\)", py["trace"][-1])
            pyname, pychan = (m.group(1), m.group(2)) if m else (None, None)
            if py["invariant"] == "NoAdversarialInstall":
                if pyname not in t["installed"]:
                    diffs.append(f"installed {t['installed']} lacks {pyname}")
            elif [[pyname, pychan]] != [r[:2] for r in t["bad_records"]]:
                diffs.append(f"offending install {t['bad_records']} vs {pyname},{pychan}")
        t.update(config=name, agrees=not diffs, differences=diffs)
        res.append(t)
        ok &= not diffs
        print(f"{name:15s} TLC {t['result']:9s} checker {py['result']:9s} {'agrees' if not diffs else 'DIFFERS: ' + '; '.join(diffs)}")
    json.dump(res, open(outpath, "w"), indent=1)
    sys.exit(0 if ok else 1)

if __name__ == "__main__":
    main(*sys.argv[1:4])
