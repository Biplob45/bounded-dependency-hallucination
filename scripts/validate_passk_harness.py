"""Check the pass@k harness on reference solutions (writes results/passk_harness_validation.json).

Usage (from the repository root): python scripts/validate_passk_harness.py data results/passk_harness_validation.json
A correct harness gives pass@1 = 1 for HumanEval's canonical solutions, 0 for empty stubs, and close to 1 for
MBPP's reference code on the 500 test tasks (one reference solution in the dataset fails its own tests)."""
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "code"))
from depbound import passk
import run_real_llm as r


def main():
    data, out = sys.argv[1], sys.argv[2]
    he = passk.load_humaneval(os.path.join(data, "HumanEval.jsonl.gz"))
    canon = {t["task_id"]: [t["canonical_solution"]] for t in he}
    stub = {t["task_id"]: ["    pass\n"] for t in he}
    mb = passk.load_mbpp(os.path.join(data, "mbpp.jsonl"), "test")
    ref = {t["task_id"]: [t["code"]] for t in mb}
    res = {"humaneval_canonical": passk.evaluate(he, canon, passk.humaneval_program, ks=(1,))[0],
           "humaneval_stub": passk.evaluate(he, stub, passk.humaneval_program, ks=(1,))[0],
           "mbpp_test_canonical": passk.evaluate(mb, ref, passk.mbpp_program, ks=(1,))[0],
           "n_he": len(he), "n_mbpp": len(mb),
           # the same reference solutions passed through the 7B runner's answer extraction
           "humaneval_canonical_via_runner_fenced": passk.evaluate(
               he, {t["task_id"]: [r.humaneval_completion(t, "```python\n" + t["prompt"] + t["canonical_solution"] + "\n```")] for t in he},
               r.humaneval_program_any, ks=(1,))[0],
           "mbpp_test_canonical_via_runner_fenced": passk.evaluate(
               mb, {t["task_id"]: [r.extract_code("```python\n" + t["code"] + "\n```")] for t in mb},
               passk.mbpp_program, ks=(1,))[0]}
    json.dump(res, open(out, "w"), indent=1)
    print(json.dumps(res))


if __name__ == "__main__":
    main()
