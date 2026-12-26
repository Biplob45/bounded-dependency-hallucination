"""Soundness of the decode-time mask under real prompt text (paper Sec. "Evaluation on public datasets").

Contexts are real prompts from Package4U (Stack Overflow and LLM-written, including HTML, code fences and
their own `pip install` lines) and BigCodeBench instructions, each followed by a dependency slot (a pip
command or a requirements.txt block).  A randomly initialised GPT-2 with a 32k byte-level BPE vocabulary
emits arbitrary tokens under the trust mask.  An independent judge (depbound.judge, which does not use the
automaton) then reads each continuation as a POSIX shell and pip would (shlex word splitting, optparse option
rules, the PEP 508 parser of `packaging`) and reports whether pip would install anything outside T.  Every
continuation is saved, so the verdicts can be re-checked.

Usage: python exp_hf_contexts.py <data dir> <results.json> [n_contexts_per_source] [samples_per_context] [--biased B]
(continuations are written next to the results as <results>.continuations.jsonl.gz)"""
import gzip, json, os, random, re, statistics, sys, time
import torch
from tokenizers import ByteLevelBPETokenizer
from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast, LogitsProcessorList
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "code"))
from depbound.names import NameIndex, normalize
from depbound.constrained import TrustConstrainedLogitsProcessor, hf_token_strings
from depbound.judge import judge_pip_line, judge_requirements_block

def contexts(raw, n, rnd):
    p4u = []
    for sub in ("SO_AT", "SO_LY", "LLM_AT", "LLM_LY"):
        for line in open(f"{raw}/package4u/{sub}.json"):
            if line.strip():
                v = json.loads(line)
                p4u.append((sub, v if isinstance(v, str) else " ".join(map(str, v.values()))))
    bcb = [("BigCodeBench", json.loads(l)["prompt"]) for l in gzip.open(f"{raw}/bigcodebench/BigCodeBench.jsonl.gz")]
    # oversample prompts that already contain fences or pip commands: the hardest case for state recovery
    hard = [c for c in p4u if "```" in c[1] or "<code>" in c[1] or "pip install" in c[1]]
    pick = rnd.sample(hard, n // 2) + rnd.sample(p4u, n - n // 2) + rnd.sample(bcb, n)
    out = []
    for src, text in pick:
        text = text[-1500:]
        out.append((src, "pip", text + "\n\nInstall the dependencies:\n$ pip install "))
        out.append((src, "requirements", text + "\n\nrequirements.txt:\n```\n"))
    return out


NAMELIKE = re.compile(r"^ ?[A-Za-z0-9][A-Za-z0-9._-]*$")


class NameBias:
    """Logits processor that adds `b` to name-like tokens (optionally after one space) and to tokens made
    only of whitespace that end a line, and subtracts `b` from tokens containing a quote character.  It turns
    the random model into an adversarial proposer of package names, so that the mask is exercised on output
    that looks like real install commands; without the mask the same model proposes untrusted names."""

    def __init__(self, strings, b):
        bias = torch.zeros(len(strings))
        for i, t in enumerate(strings):
            if t is None:
                continue
            if NAMELIKE.match(t):
                bias[i] = b
            elif t.strip() == "" and "\n" in t:
                bias[i] = 2 * b                      # few tokens end a line: favour them so lines complete
            elif "'" in t or '"' in t:
                bias[i] = -b
        self.bias = bias

    def __call__(self, input_ids, scores):
        return scores + self.bias.to(scores.dtype)


def main():
    """Plain run: masked generation with the random model.  With --biased B: the name-biased model, with
    the mask (key prefix 'masked|') and without it ('unmasked|', a positive control for the judge)."""
    args = [x for x in sys.argv[1:] if not x.startswith("--")]
    bias_b = float(sys.argv[sys.argv.index("--biased") + 1]) if "--biased" in sys.argv else None
    if bias_b is not None:
        args = [x for x in args if x != sys.argv[sys.argv.index("--biased") + 1]]
    ddir, outp = args[0], args[1]
    n = int(args[2]) if len(args) > 2 else 100
    k = int(args[3]) if len(args) > 3 else 8
    rnd = random.Random(0)
    top = json.load(open(f"{ddir}/top-pypi.json"))["rows"]
    T = NameIndex([r["project"] for r in top[:15000]])
    TSET = {normalize(r["project"]) for r in top[:15000]}
    meta = [json.loads(l) for l in open(f"{ddir}/pypi_meta.jsonl")]
    corpus = [f"{m.get('summary','')}\n$ pip install {m['name']}\n" for m in meta if not m.get("missing")]
    bpe = ByteLevelBPETokenizer()
    bpe.train_from_iterator(corpus, vocab_size=32000, min_frequency=1, special_tokens=["<|eos|>"])
    tok = PreTrainedTokenizerFast(tokenizer_object=bpe._tokenizer, eos_token="<|eos|>")
    torch.manual_seed(0)
    model = GPT2LMHeadModel(GPT2Config(vocab_size=len(tok), n_layer=2, n_embd=64, n_head=2, n_positions=2048)).eval()
    ctxs = contexts(f"{ddir}/raw", n, rnd)
    res = {"vocab": len(tok), "n_contexts": len(ctxs), "samples_per_context": k, "name_bias": bias_b, "by": {}}
    t0 = time.time()
    strings = hf_token_strings(tok)                     # computed once, shared by all contexts
    conditions = [("", True)] if bias_b is None else [("masked|", True), ("unmasked|", False)]
    pre = [NameBias(strings, bias_b)] if bias_b is not None else []
    dump = gzip.open(re.sub(r"\.json$", "", outp) + ".continuations.jsonl.gz", "wt")
    for ci, (src, slot, prompt) in enumerate(ctxs):
        if ci % 20 == 0:
            print(f"context {ci}/{len(ctxs)}  {time.time() - t0:.0f}s", flush=True)
        enc = tok(prompt, return_tensors="pt")
        if enc["input_ids"].shape[1] > 2000:
            enc = {kk: v[:, -2000:] for kk, v in enc.items()}
        for cond, masked in conditions:
            proc = TrustConstrainedLogitsProcessor(tok, T, token_strings=strings)
            if bias_b is not None:
                torch.manual_seed(1000 + ci)            # same randomness for both conditions of a context
            gens = model.generate(**enc, do_sample=True, max_new_tokens=48, num_return_sequences=k, top_k=0,
                                  logits_processor=LogitsProcessorList(pre + ([proc] if masked else [])),
                                  pad_token_id=tok.eos_token_id)
            key = f"{cond}{'Package4U' if src != 'BigCodeBench' else 'BigCodeBench'}|{slot}"
            b = res["by"].setdefault(key, {"generations": 0, "status": {}, "installed_names": 0, "violations": 0,
                                            "constrained_steps": 0, "unconstrained_generations": 0,
                                            "violation_examples": []})
            for g in gens:
                cont = tok.decode(g[enc["input_ids"].shape[1]:], skip_special_tokens=True)
                v = (judge_pip_line if slot == "pip" else judge_requirements_block)(cont, TSET)
                b["generations"] += 1
                b["status"][v["status"]] = b["status"].get(v["status"], 0) + 1
                b["installed_names"] += sum(1 for x in v["installs"]
                                            if not x.startswith(("URL:", "PATH:", "INDEX:", "EDITABLE:")))
                b["violations"] += v["violation"]
                if v["violation"] and len(b["violation_examples"]) < 5:
                    b["violation_examples"].append({"continuation": cont[:200], "untrusted": v["untrusted"]})
                dump.write(json.dumps({"context": ci, "condition": cond.rstrip("|") or "masked", "source": src,
                                       "slot": slot, "continuation": cont, "status": v["status"],
                                       "violation": v["violation"]}) + "\n")
            if masked:
                b["constrained_steps"] += proc.n_constrained_steps
                if proc.n_constrained_steps == 0:
                    b["unconstrained_generations"] += k    # state recovery failed to see the slot
    for b in res["by"].values():
        b["violation_rate"] = b["violations"] / max(1, b["generations"])
    dump.close()
    res["judge"] = "depbound.judge (shlex + optparse rules + packaging PEP 508)"
    res["runtime_s"] = time.time() - t0
    json.dump(res, open(outp, "w"), indent=1)
    print(json.dumps(res, indent=1)[:3000])


if __name__ == "__main__":
    main()
