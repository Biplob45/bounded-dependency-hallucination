"""Explicit-state breadth-first model checker for InstallPipeline.tla.

This is a line-by-line transliteration of the TLA+ actions (same names, same guards, same
updates), kept as an independent second checker next to TLC.
It explores the full reachable state graph from Init under Next and checks the invariants,
returning a shortest counterexample trace if one is violated.  TLC 2.15 with the VIEW
MCView (same log abstraction) gives the same results on every configuration; rerun it with
bash run_tlc.sh /path/to/tla2tools.jar, which also runs tlc_compare.py.

Usage: python modelcheck.py [Hardened|Naive|NonAtomic|HardenedSquat|all]"""
import json, sys, time
from collections import deque

NAMES = ("good", "lib", "squat", "typo")
ATT = frozenset({"squat", "typo"})
TRUSTED0 = frozenset({"good", "lib"})
DEPS = {"good": frozenset({"lib"}), "lib": frozenset({"typo"}), "squat": frozenset(), "typo": frozenset()}
CHANNELS = ("agent", "reqfile", "transitive", "altindex")
ADMIT_AGE, MAX_AGE = 2, 2

CONFIGS = {
    "Hardened":      dict(gate=frozenset(CHANNELS), atomic=True,  inv=("TypeOK", "NoBypass")),
    "Naive":         dict(gate=frozenset({"agent"}), atomic=True, inv=("TypeOK", "NoBypass")),
    "NonAtomic":     dict(gate=frozenset(CHANNELS), atomic=False, inv=("TypeOK", "NoBypass")),
    "NaiveUntrusted": dict(gate=frozenset({"agent"}), atomic=True, inv=("TypeOK", "InstalledWereTrusted")),
    "HardenedSquat": dict(gate=frozenset(CHANNELS), atomic=True,  inv=("TypeOK", "NoAdversarialInstall")),
}

# state = (registry, age(tuple), trusted, suggested, pending, approved, installed, log)
def init():
    age = tuple(MAX_AGE if n in TRUSTED0 else 0 for n in NAMES)
    E = frozenset()
    return (TRUSTED0, age, TRUSTED0, E, E, E, E, (True, True))

def setage(age, n, v):
    a = list(age); a[NAMES.index(n)] = v; return tuple(a)

def obs(log, via_gate, trusted_now):
    """Observer abstraction of the TLA+ history variable `log`: the invariants only read
    'all records viaGate' and 'all records trustedAtInstall', and log only grows, so the pair
    (allGated, allTrusted) is an exact projection for checking them."""
    g, t = log
    return (g and via_gate, t and trusted_now)

def available(n, ch, registry):
    return True if ch == "altindex" else n in registry

def successors(s, cfg):
    reg, age, tr, sug, pen, app, ins, log = s
    out = []
    for n in NAMES:
        # Register(n)
        if n in ATT and n not in reg:
            out.append(("Register", n, (reg | {n}, setage(age, n, 0), tr, sug, pen, app, ins, log)))
        # Admit(n)
        if n in reg and n not in tr and age[NAMES.index(n)] >= ADMIT_AGE:
            out.append(("Admit", n, (reg, age, tr | {n}, sug, pen, app, ins, log)))
        # Detect(n)
        if n in ATT and n in reg:
            out.append(("Detect", n, (reg - {n}, setage(age, n, 0), tr - {n}, sug, pen, app, ins, log)))
        # Suggest(n)
        if n not in sug:
            out.append(("Suggest", n, (reg, age, tr, sug | {n}, pen, app, ins, log)))
        # RequestDeps(n)
        if n in ins and any((d, "transitive") not in pen for d in DEPS[n]):
            out.append(("RequestDeps", n, (reg, age, tr, sug, pen | {(d, "transitive") for d in DEPS[n]}, app, ins, log)))
    # Tick
    if any(n in reg and n not in tr and age[i] < MAX_AGE for i, n in enumerate(NAMES)):
        na = tuple(a + 1 if (n in reg and n not in tr and a < MAX_AGE) else a for n, a in zip(NAMES, age))
        out.append(("Tick", "", (reg, na, tr, sug, pen, app, ins, log)))
    for n in NAMES:
        for ch in CHANNELS:
            # Request(n, ch)
            if ch != "transitive" and n in sug and (n, ch) not in pen:
                out.append(("Request", (n, ch), (reg, age, tr, sug, pen | {(n, ch)}, app, ins, log)))
            # GateInstall(n, ch)
            if cfg["atomic"] and ch in cfg["gate"] and (n, ch) in pen and n in tr and available(n, ch, reg):
                out.append(("GateInstall", (n, ch), (reg, age, tr, sug, pen - {(n, ch)}, app, ins | {n},
                                                      obs(log, True, True))))
            # GateApprove(n, ch)
            if (not cfg["atomic"]) and ch in cfg["gate"] and (n, ch) in pen and n in tr:
                out.append(("GateApprove", (n, ch), (reg, age, tr, sug, pen - {(n, ch)}, app | {(n, ch)}, ins, log)))
            # FetchInstall(n, ch)
            if (n, ch) in app and available(n, ch, reg):
                out.append(("FetchInstall", (n, ch), (reg, age, tr, sug, pen, app - {(n, ch)}, ins | {n},
                                                       obs(log, True, n in tr))))
            # DirectInstall(n, ch)
            if ch not in cfg["gate"] and (n, ch) in pen and available(n, ch, reg):
                out.append(("DirectInstall", (n, ch), (reg, age, tr, sug, pen - {(n, ch)}, app, ins | {n},
                                                        obs(log, False, n in tr))))
    return out

def invariants(s):
    reg, age, tr, sug, pen, app, ins, log = s
    return {
        "TypeOK": tr <= reg and all(0 <= a <= MAX_AGE for a in age),
        "NoBypass": log[0] and log[1],
        "InstalledWereTrusted": log[1],
        "NoAdversarialInstall": not (ins & ATT),
    }

def check(name):
    cfg = CONFIGS[name]
    t0 = time.time()
    s0 = init()
    parent = {s0: None}
    q = deque([s0]); n_trans = 0; depth = {s0: 0}
    while q:
        s = q.popleft()
        inv = invariants(s)
        bad = [i for i in cfg["inv"] if not inv[i]]
        if bad:
            trace = []
            cur = s
            while cur is not None:
                p = parent[cur]
                trace.append(p[1] if p else ("Init", ""))
                cur = p[0] if p else None
            trace.reverse()
            return dict(config=name, result="VIOLATED", invariant=bad[0], states=len(parent),
                        transitions=n_trans, depth=depth[s], seconds=round(time.time() - t0, 2),
                        trace=[f"{a} {b}" for a, b in trace])
        for act, arg, t in successors(s, cfg):
            n_trans += 1
            if t not in parent:
                parent[t] = (s, (act, arg)); depth[t] = depth[s] + 1
                q.append(t)
    return dict(config=name, result="HOLDS", invariants=list(cfg["inv"]), states=len(parent),
                transitions=n_trans, diameter=max(depth.values()), seconds=round(time.time() - t0, 2))

if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    names = list(CONFIGS) if which == "all" else [which]
    res = [check(n) for n in names]
    for r in res:
        print(json.dumps({k: v for k, v in r.items() if k != "trace"}))
        if "trace" in r:
            print("  shortest counterexample:", " -> ".join(r["trace"]))
    if len(sys.argv) > 2:
        json.dump(res, open(sys.argv[2], "w"), indent=1)
