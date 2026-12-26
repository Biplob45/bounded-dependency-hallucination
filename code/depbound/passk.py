"""pass@k harness for HumanEval / MBPP (unbiased estimator of Chen et al., 2021).
Programs run in a separate Python process with a wall-clock timeout and resource limits.
WARNING: this executes model-generated code; run it in a disposable container/Colab runtime."""
import gzip, json, math, os, resource, subprocess, sys, tempfile
import numpy as np


def pass_at_k(n, c, k):
    """Unbiased estimator 1 - C(n-c, k)/C(n, k)."""
    if n - c < k:
        return 1.0
    return 1.0 - float(np.prod(1.0 - k / np.arange(n - c + 1, n + 1)))


def _limits():
    resource.setrlimit(resource.RLIMIT_AS, (2 << 30, 2 << 30))
    resource.setrlimit(resource.RLIMIT_CPU, (20, 20))


def run_program(src, timeout=10.0):
    with tempfile.TemporaryDirectory() as d:
        f = os.path.join(d, "prog.py")
        open(f, "w").write(src)
        try:
            r = subprocess.run([sys.executable, "-I", f], cwd=d, capture_output=True, timeout=timeout,
                               preexec_fn=_limits, env={"PATH": "/usr/bin:/bin"})
            return r.returncode == 0
        except subprocess.TimeoutExpired:
            return False


def load_humaneval(path):
    return [json.loads(l) for l in gzip.open(path, "rt")]


def load_mbpp(path, split="test"):
    rows = [json.loads(l) for l in open(path)]
    rng = {"test": (11, 511), "train": (601, 975), "validation": (511, 601), "prompt": (1, 11)}[split]
    return [r for r in rows if rng[0] <= r["task_id"] < rng[1]]


def humaneval_program(task, completion):
    return task["prompt"] + completion + "\n\n" + task["test"] + f"\ncheck({task['entry_point']})\n"


def mbpp_program(task, code):
    return (task.get("test_setup_code") or "") + "\n" + code + "\n\n" + "\n".join(task["test_list"]) + "\n"


def evaluate(tasks, samples, program_fn, ks=(1, 5, 10)):
    """samples: dict task_id -> list of completions."""
    per = {}
    for t in tasks:
        comps = samples.get(t["task_id"], [])
        c = sum(run_program(program_fn(t, s)) for s in comps)
        per[t["task_id"]] = (len(comps), c)
    out = {}
    for k in ks:
        vals = [pass_at_k(n, c, k) for n, c in per.values() if n >= k]
        if vals:
            out[f"pass@{k}"] = float(np.mean(vals))
    return out, per
