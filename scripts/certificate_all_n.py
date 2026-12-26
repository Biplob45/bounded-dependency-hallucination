"""Recompute the 7B certificates over all n masked generations (paper Sec. RQ9, supplement S6).

run_real_llm.py, as used for the Kaggle runs, averaged X = 1 - prod_t(1 - beta_t) only over the generations that
had at least one constrained step.  A generation without one has W = 1 and X = 0 (Theorem 2), so the estimate
over all n generations is  (saved estimate) * m / n,  where m is the number of generations with a constrained step.
The run did not save m, so this script recounts it from the saved texts.  A masked generation has a constrained
step if and only if its text contains an install trigger (pip/pip3/pipx/python -m pip/uv pip install, uv/poetry
add) not followed by a word character, or a fenced requirements block: after such a trigger the next token is
masked (every byte-level vocabulary has whitespace-led tokens such as " @" or " /" that the automaton rejects
at the start of an argument), and without either the automaton never constrains a step.
  python certificate_all_n.py ../results/real_7b   (writes certificates_all_n.json there)"""
import glob, gzip, json, math, os, re, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "code"))
from depbound.constrained import SlotAutomaton

TRIG = re.compile(r"(?:^|[\s`$>(;&|])(?:pip3?|python3?\s+-m\s+pip|uv\s+pip|pipx)\s+install(?![A-Za-z0-9_])"
                  r"|(?:^|[\s`$>(;&|])(?:uv|poetry)\s+add(?![A-Za-z0-9_])")


def has_constrained_step(text):
    if TRIG.search(text):
        return True
    lines = text.split("\n")
    return any(SlotAutomaton._in_requirements_block("\n".join(lines[:k]) + "\n") for k in range(1, len(lines)))


def main(d):
    out = {}
    for f in sorted(glob.glob(os.path.join(d, "real_*.json"))):
        res = json.load(open(f))
        gz = f[:-5] + ".samples.jsonl.gz"
        if not os.path.exists(gz):
            continue
        texts = {}
        for line in gzip.open(gz, "rt"):
            o = json.loads(line)
            texts.setdefault(o["run"], []).append(o["text"])
        for key, r in res["runs"].items():
            if "certified_estimate" not in r or key not in texts:
                continue
            n = len(texts[key]); m = sum(has_constrained_step(t) for t in texts[key])
            est = r["certified_estimate"] * m / n
            out[key] = {"n": n, "n_with_constrained_step": m, "estimate_saved_over_m": r["certified_estimate"],
                        "certified_estimate": est,
                        "certified_ucb_hoeffding_95": min(1.0, est + math.sqrt(math.log(20) / (2 * n)))}
    json.dump(out, open(os.path.join(d, "certificates_all_n.json"), "w"), indent=1)
    print(json.dumps({k: (v["n_with_constrained_step"], round(v["certified_estimate"], 4)) for k, v in out.items()}, indent=0))


if __name__ == "__main__":
    main(sys.argv[1])
