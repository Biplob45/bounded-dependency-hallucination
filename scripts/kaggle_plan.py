"""Run the 7B-model experiments as one plan with checkpoints (used by notebooks/kaggle_7b_runs.ipynb).

Each unit (task, prompt variant, temperature, decoder) is saved as soon as it finishes, and every batch inside a
unit is written to partial/ as it finishes, so a session that stops early loses at most one batch; a later
session skips finished units and resumes an unfinished one from its partial file."""
import argparse, glob, gzip, json, os, shutil, sys, time, zipfile
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "code"))
import run_real_llm as r

# Sized for one Kaggle T4 x2 session per model (see the guide); order = priority.
PLAN = [
    dict(task="deps",         n_prompts=300, samples=5, taus="0.2,1.0", max_new_tokens=48,  batch=4),
    dict(task="package4u",    n_prompts=200, samples=3, taus="0.2,1.0", max_new_tokens=192, batch=4),
    dict(task="bigcodebench", n_prompts=200, samples=3, taus="0.2",     max_new_tokens=192, batch=4),
    dict(task="inject",       n_prompts=100, samples=3, taus="0.6",     max_new_tokens=48,  batch=4),
    dict(task="humaneval",    n_prompts=0,   samples=5, taus="0.2",     max_new_tokens=384, batch=4),
    dict(task="mbpp",         n_prompts=200, samples=5, taus="0.2",     max_new_tokens=384, batch=4),
]


# Results computed with the masking processor as fixed on 19 December 2026 carry this marker.  Masked runs
# without it (from the first Kaggle session) are dropped by strip_unfixed() and computed again; unmasked
# runs do not depend on the processor and are kept.
MASK_FIX = "2026-12-19"


def strip_unfixed(out_dir, log=print):
    """Drop the masked runs of every results file in out_dir that lacks the MASK_FIX marker (and their saved
    samples), keep its unmasked runs, and mark the file.  Returns the number of runs dropped."""
    dropped = 0
    for f in sorted(glob.glob(os.path.join(out_dir, "real_*.json"))):
        d = json.load(open(f))
        if d.get("mask_fix") == MASK_FIX:
            continue
        old = list(d.get("runs", {}))
        d["runs"] = {k: v for k, v in d.get("runs", {}).items() if k.endswith("|none")}
        dropped += len(old) - len(d["runs"])
        gz = f[:-5] + ".samples.jsonl.gz"
        if os.path.exists(gz):
            keep = [l for l in gzip.open(gz, "rt") if json.loads(l)["run"].endswith("|none")]
            with gzip.open(gz + ".tmp", "wt") as fh:
                fh.writelines(keep)
            os.replace(gz + ".tmp", gz)
        d["mask_fix"] = MASK_FIX
        json.dump(d, open(f + ".tmp", "w"), indent=1); os.replace(f + ".tmp", f)
        log(f"{os.path.basename(f)}: kept {len(d['runs'])} unmasked runs, dropped {len(old) - len(d['runs'])} masked runs")
    for f in glob.glob(os.path.join(out_dir, "partial", "*.jsonl")):
        if not os.path.basename(f).endswith("_none.jsonl"):
            os.remove(f)                                # unfinished masked units of the first session
    return dropped


def run_plan(model_name, data, out_dir, hours, plan=PLAN, dtype="auto", load_4bit=False,
             decoders="none,trust,registry", log=print):
    t_start = time.time(); deadline = t_start + 3600 * hours
    os.makedirs(out_dir, exist_ok=True)
    tag = model_name.rstrip("/").split("/")[-1]
    tok, model = r.load_model(model_name, dtype, load_4bit)
    log(f"model loaded in {time.time() - t_start:.0f}s on {[str(p.device) for p in list(model.parameters())[:1]]}")
    T, R, meta, top = r.build_sets(data)
    log(f"|T| = {len(T)}, |R| = {len(R)}")
    status = {}
    for unit in plan:
        args = argparse.Namespace(data=data, decoders=decoders, dtype=dtype, load_4bit=load_4bit, as_of=r.AS_OF,
                                  partial_dir=os.path.join(out_dir, "partial"), seeded=True, **unit)
        outp = os.path.join(out_dir, f"real_{tag}_{unit['task']}.json")
        res = json.load(open(outp)) if os.path.exists(outp) else \
            {"model": model_name, "task": unit["task"], "T": len(T), "R": len(R), "settings": unit,
             "runs": {}, "env": r.env_info(args), "mask_fix": MASK_FIX}
        def save(res_, key, outs, outp=outp):
            json.dump(res_, open(outp + ".tmp", "w"), indent=1); os.replace(outp + ".tmp", outp)
            with gzip.open(outp[:-5] + ".samples.jsonl.gz", "at") as f:
                for o in outs:
                    f.write(json.dumps({"run": key, "prompt_idx": o["prompt_idx"], "text": o["text"],
                                        "finished": o["finished"]}) + "\n")
        done = r.run_task(model, tok, args, T, R, meta, top, res, save, deadline, log=log)
        status[unit["task"]] = "complete" if done else "incomplete"
        log(f"== {unit['task']}: {status[unit['task']]} ({(time.time() - t_start) / 3600:.2f} h so far)")
    json.dump({"model": model_name, "status": status, "hours": (time.time() - t_start) / 3600},
              open(os.path.join(out_dir, f"status_{tag}.json"), "w"), indent=1)
    return status


def import_previous(input_root, out_dir, log=print):
    """Copy results of an earlier session (attached as input) so finished units are skipped."""
    os.makedirs(out_dir, exist_ok=True); n = 0
    for f in glob.glob(os.path.join(input_root, "**", "real_*.json"), recursive=True):
        dst = os.path.join(out_dir, os.path.basename(f))
        if os.path.exists(dst) and len(json.load(open(f)).get("runs", {})) <= len(json.load(open(dst)).get("runs", {})):
            continue                                   # keep the copy with more finished units
        shutil.copy(f, dst); n += 1; log(f"resumed from {f}")
        gz = f[:-5] + ".samples.jsonl.gz"
        if os.path.exists(gz):
            shutil.copy(gz, dst[:-5] + ".samples.jsonl.gz")
    for f in glob.glob(os.path.join(input_root, "**", "partial", "*.jsonl"), recursive=True):
        dst = os.path.join(out_dir, "partial", os.path.basename(f)); os.makedirs(os.path.dirname(dst), exist_ok=True)
        if not os.path.exists(dst) or os.path.getsize(f) > os.path.getsize(dst):
            shutil.copy(f, dst); n += 1; log(f"resumed unfinished unit from {f}")
    return n


def zip_results(out_dir, zip_path):
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(glob.glob(os.path.join(out_dir, "**", "*"), recursive=True)):
            if os.path.isfile(f):
                z.write(f, os.path.join("results_7b", os.path.relpath(f, out_dir)))
    return zip_path
