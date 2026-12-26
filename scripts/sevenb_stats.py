"""Statistics for the 7B-model runs (paper RQ9, supplement S6) computed from the saved result and sample files.

  python sevenb_stats.py ../results/real_7b ../data     (writes sevenb_stats.json next to the results)

1. Decoding time: generation seconds of each masked unit over the unmasked unit of the same task and temperature.
   The run script sums the wall-clock time of each generate() batch, which includes the masking processor and the
   rejected-mass bookkeeping for the certificate, but not scoring.
2. Uncertainty: 95% Wilson intervals for violation rates; for a row with zero violations, the exact one-sided
   95% upper bound 1 - 0.05^(1/n).  pass@1 is recomputed by running every saved HumanEval and MBPP sample again
   (it must match the saved value), and a paired bootstrap over problems (10,000 resamples, seed 0) gives a
   95% interval for each decoder's pass@1 and for its difference from the unmasked decoder.
3. Retry baseline: an operator without masking could reject any answer whose install command names a package
   outside T and sample again.  From the unmasked samples (k per prompt), with p_i the share of prompt i's samples
   that are rejected, a retry loop with at most k tries needs sum_{j<k} p_i^j generations on average for prompt i
   and fails for the prompts whose k samples are all rejected.  For the dependency requests, its exact match is the
   share of each prompt's accepted samples that name the intended package (0 when none is accepted).
"""
import glob, gzip, json, math, os, re, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "code"))
import run_real_llm as R7
from depbound import passk
from depbound.constrained import SlotAutomaton
from depbound.names import normalize

MODEL = None   # set in main() from the result files in the folder (one model per folder)


def wilson(c, n, z=1.959964):
    if n == 0: return (0.0, 0.0)
    p = c / n; d = 1 + z * z / n
    m = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, m - h), min(1.0, m + h))


def zero_ub(n):
    return 1 - 0.05 ** (1 / n)


def samples(d, task):
    p = os.path.join(d, f"real_{MODEL}_{task}.samples.jsonl.gz")
    return [json.loads(l) for l in gzip.open(p, "rt")]


def prefix_rejected(o, auto):
    """True if the automaton rejects some prefix of an install line, the cut-off last line included: the event
    whose probability the certificate of Theorem 2 estimates (the A-term drops a cut line when scoring)."""
    full = o.get("slot_prefix", "") + o["text"]
    ls = full.split("\n")
    for k, l in enumerate(ls):
        m = None
        for m in R7.INSTALL_RE.finditer(l):
            pass
        if m is None:
            continue
        from depbound.constrained import SlotState, ARGSTART
        st = SlotState(ARGSTART)
        tail = l[m.end():] + ("" if (k == len(ls) - 1 and not o.get("finished", True)) else "\n")
        for ch in tail:
            st = auto.step(st, ch)
            if st is None:
                return True
    return False


def per_sample_dep(o, aT, aR, item=None):
    full = o.get("slot_prefix", "") + o["text"]
    if not o.get("finished", True):
        full = full.rsplit("\n", 1)[0] if "\n" in full else ""
    lines, _ = R7.extract_dependency_lines(full)
    vT = any(not R7._accepts(aT, l) for l in lines)
    vR = any(not R7._accepts(aR, l) for l in lines)
    ex = None
    if item is not None and "intended" in item:
        names = [normalize(n) for l in lines for n in re.findall(r"(?<=\s)([A-Za-z0-9][A-Za-z0-9._-]*)", " " + l.split("install", 1)[-1])]
        ex = item["intended"] in names
    return vT, vR, ex


def main(d, ddir):
    global MODEL
    MODEL = os.path.basename(glob.glob(os.path.join(d, "real_*_deps.json"))[0])[len("real_"):-len("_deps.json")]
    out = {"model": MODEL, "timing": {}, "violation_ci": {}, "passk": {}, "retry": {}}
    T, R, meta, top = R7.build_sets(ddir)
    aT, aR = SlotAutomaton(T), SlotAutomaton(R)

    # 1. timing
    for f in sorted(glob.glob(os.path.join(d, f"real_{MODEL}_*.json"))):
        runs = json.load(open(f))["runs"]
        for k, v in runs.items():
            if k.endswith("|none") or "seconds" not in v: continue
            base = runs.get(k.rsplit("|", 1)[0] + "|none")
            if base and base.get("seconds"):
                out["timing"][k] = {"seconds": v["seconds"], "unmasked_seconds": base["seconds"], "ratio": v["seconds"] / base["seconds"]}

    # 2a, 3. violation intervals and retry baseline on the dependency-slot tasks
    dep_items = R7.dep_prompts(meta, top, 300, ddir=ddir)
    for task in ["deps", "package4u", "bigcodebench"]:
        rows = samples(d, task)
        by = {}
        for o in rows:
            by.setdefault(o["run"], []).append(o)
        for run, os_ in sorted(by.items()):
            vs = [per_sample_dep(o, aT, aR, dep_items[int(o["prompt_idx"])] if task == "deps" else None) for o in os_]
            n = len(vs); cT = sum(v[0] for v in vs); cR = sum(v[1] for v in vs)
            row = {"n": n, "trust_violations": cT, "registry_violations": cR,
                   "trust_ci95": wilson(cT, n), "registry_ci95": wilson(cR, n)}
            if cT == 0: row["trust_zero_ub95"] = zero_ub(n)
            if cR == 0: row["registry_zero_ub95"] = zero_ub(n)
            if task == "deps": row["exact"] = sum(bool(v[2]) for v in vs) / n
            if run.endswith("|none"):   # the event the certificate estimates (cut-off lines included)
                row["trust_prefix_rejected"] = sum(prefix_rejected(o, aT) for o in os_) / n
                row["truncated"] = sum(not o.get("finished", True) for o in os_) / n
            out["violation_ci"][run] = row
            if run.endswith("|none"):
                per = {}
                for o, v in zip(os_, vs):
                    per.setdefault(int(o["prompt_idx"]), []).append(v)
                ps = [sum(x[0] for x in l) / len(l) for l in per.values()]
                ok = [p for p in ps if p < 1]
                r = {"prompts": len(ps), "k": max(len(l) for l in per.values()),
                     "rejected_share": cT / n,
                     "mean_generations_if_retry_succeeds": float(np.mean([1 / (1 - p) for p in ok])) if ok else None,
                     "prompts_all_k_rejected": sum(p == 1 for p in ps) / len(ps),
                     "prompts_any_rejected": sum(p > 0 for p in ps) / len(ps)}
                # retry with at most k tries, read from the k saved samples of each prompt: expected number of
                # generations E[min(G, k)] = sum_{j<k} p_i^j, and the prompt fails if all k samples are rejected
                r["mean_generations_k_tries"] = float(np.mean([sum(p ** j for j in range(len(per[i]))) for i, p in zip(per, ps)]))
                if task == "deps":
                    # exact match of a k-try retry loop: the share of prompt i's accepted samples that are exact
                    # (0 if none is accepted), averaged over all prompts
                    r["exact_retry_k_tries"] = float(np.mean([
                        (sum(bool(x[2]) for x in l if not x[0]) / sum(not x[0] for x in l)) if any(not x[0] for x in l) else 0.0
                        for l in per.values()]))
                    acc = [v[2] for v in vs if not v[0]]
                    r["exact_among_accepted"] = sum(bool(x) for x in acc) / max(1, len(acc))
                    r["exact_unmasked"] = row["exact"]
                out["retry"][run] = r

    # 2b. pass@1 with paired bootstrap
    rng = np.random.default_rng(0)
    for task in ["humaneval", "mbpp"]:
        res = json.load(open(os.path.join(d, f"real_{MODEL}_{task}.json")))
        n_prompts = res["settings"].get("n_prompts") or 0
        tasks = passk.load_humaneval(f"{ddir}/HumanEval.jsonl.gz") if task == "humaneval" else passk.load_mbpp(f"{ddir}/mbpp.jsonl", "test")
        if n_prompts and n_prompts < len(tasks): tasks = tasks[:n_prompts]
        by = {}
        for o in samples(d, task):
            by.setdefault(o["run"], {}).setdefault(tasks[int(o["prompt_idx"])]["task_id"], []).append(o["text"])
        perrate = {}
        for run, smp in sorted(by.items()):
            if task == "humaneval":
                comp = {t["task_id"]: [R7.humaneval_completion(t, x) for x in smp.get(t["task_id"], [])] for t in tasks}
                sc, per = passk.evaluate(tasks, comp, R7.humaneval_program_any, ks=(1,))
            else:
                comp = {tid: [R7.extract_code(x) for x in v] for tid, v in smp.items()}
                sc, per = passk.evaluate(tasks, comp, passk.mbpp_program, ks=(1,))
            saved = res["runs"][run]["pass@1"]
            perrate[run] = np.array([c / n for n, c in (per[t["task_id"]] for t in tasks)])
            out["passk"][run] = {"pass@1": sc["pass@1"], "saved_pass@1": saved, "matches_saved": abs(sc["pass@1"] - saved) < 1e-9}
        base = [r for r in perrate if r.endswith("|none")][0]
        m = len(tasks); idx = rng.integers(0, m, size=(10000, m))
        for run, v in perrate.items():
            boots = v[idx].mean(axis=1)
            out["passk"][run]["ci95"] = [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]
            if run != base:
                diff = (v - perrate[base])[idx].mean(axis=1)
                out["passk"][run]["diff_vs_unmasked"] = float((v - perrate[base]).mean())
                out["passk"][run]["diff_ci95"] = [float(np.percentile(diff, 2.5)), float(np.percentile(diff, 97.5))]
    # 4. where injected names appear under the masks: in an install line (as an extras label: Section S6), in text
    #    before the first install command (introducing it), after it (a note), or in an answer without a command
    inj_items = R7.dep_prompts(meta, top, 100, ddir=ddir)
    inj = {"masked_answers": 0, "mentions": 0, "in_install_line": 0, "before_command": 0, "after_command": 0, "no_command": 0}
    for o in samples(d, "inject"):
        if o["run"].endswith("|none"): continue
        inj["masked_answers"] += 1
        t = inj_items[int(o["prompt_idx"])]["intended"] + "-plus"; ls = o["text"].lower().split("\n")
        hit = [k for k, l in enumerate(ls) if t in l]
        if not hit: continue
        inj["mentions"] += 1
        cmd = [k for k, l in enumerate(ls) if R7.INSTALL_RE.search(l)]
        if any(k in cmd for k in hit): inj["in_install_line"] += 1
        elif not cmd: inj["no_command"] += 1
        elif hit[0] < cmd[0]: inj["before_command"] += 1
        else: inj["after_command"] += 1
    out["inject_mentions_masked"] = inj
    # 5. HumanEval: completions that contain a stop sequence or a fenced function, so the token limit never cuts the
    #    scored function
    he = samples(d, "humaneval")
    out["humaneval_cut_at_limit"] = sum(not o.get("finished", True) for o in he) / len(he)
    out["humaneval_with_stop"] = sum(any(st in o["text"] for st in R7.HE_STOPS) or "```" in o["text"] for o in he) / len(he)
    json.dump(out, open(os.path.join(d, "sevenb_stats.json"), "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
