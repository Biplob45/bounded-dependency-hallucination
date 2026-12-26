"""End-to-end soundness check of TrustConstrainedLogitsProcessor inside HuggingFace generate(),
with multi-character byte-level BPE tokens (paper Sec. VIII-A, Theorem 1).  A randomly initialised
GPT-2 is used on purpose: it emits arbitrary token sequences, which is the hardest case for the
mask.  Also times the per-step mask computation at two vocabulary sizes.
Usage: python exp_hf_soundness.py <data dir> <results.json> [n_samples]"""
import json, os, sys, time, datetime, statistics
import torch
from tokenizers import ByteLevelBPETokenizer
from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast, LogitsProcessorList
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "code"))
from depbound.names import NameIndex, load_pypi_simple
from depbound.constrained import TrustConstrainedLogitsProcessor, SlotAutomaton, SlotState, ARGSTART, REQSTART, INSTALL_RE

def run(ddir, n, vocab, T, R, res):
    meta = [json.loads(l) for l in open(f"{ddir}/pypi_meta.jsonl")]
    corpus = [f"{m.get('summary','')}\n$ pip install {m['name']}\n" for m in meta if not m.get("missing")]
    bpe = ByteLevelBPETokenizer()
    bpe.train_from_iterator(corpus, vocab_size=vocab, min_frequency=1, special_tokens=["<|eos|>"])
    tok = PreTrainedTokenizerFast(tokenizer_object=bpe._tokenizer, eos_token="<|eos|>")
    torch.manual_seed(0)
    model = GPT2LMHeadModel(GPT2Config(vocab_size=len(tok), n_layer=2, n_embd=64, n_head=2, n_positions=256)).eval()
    out = {"vocab": len(tok)}
    for slot, prompt, start in [("pip", "Set up the environment:\n$ pip install ", ARGSTART),
                                ("requirements", "Create requirements.txt:\n```text\n", REQSTART)]:
        for label, idx in [("T", T), ("R", R)]:
            proc = TrustConstrainedLogitsProcessor(tok, idx)
            enc = tok(prompt, return_tensors="pt")
            viol = 0; names = 0; t = time.perf_counter()
            gens = model.generate(**enc, do_sample=True, max_new_tokens=16, num_return_sequences=n, top_k=0,
                                  logits_processor=LogitsProcessorList([proc]), pad_token_id=tok.eos_token_id)
            dt = time.perf_counter() - t
            auto = SlotAutomaton(idx)
            for g in gens:
                text = tok.decode(g[enc["input_ids"].shape[1]:], skip_special_tokens=True)
                st = SlotState(start, "", start == REQSTART)
                ok = True
                for ch in text:                       # every prefix of the continuation must be accepted
                    st = auto.step(st, ch)
                    if st is None:
                        ok = False; break
                if ok and not auto.accepts_eos(st):   # truncated mid-name by max_new_tokens: only a prefix
                    pass                              # (prefix of a T-name; not an emitted name)
                viol += (not ok)
                names += text.count(" ") + 1
            out[f"{slot}|{label}"] = {"samples": n, "violations": viol,
                                      "constrained_steps": proc.n_constrained_steps,
                                      "ms_per_constrained_step": 1000 * dt / max(1, proc.n_constrained_steps),
                                      "example": tok.decode(gens[0][enc["input_ids"].shape[1]:], skip_special_tokens=True)[:80]}
            print(vocab, slot, label, out[f"{slot}|{label}"], flush=True)
    # Slot boundary: the prompt ends just before the space that opens the slot, so the first generated token
    # usually carries that space together with the first characters of a name (" requests").  Every install line
    # of prompt + continuation is read from the start of its argument; an unfinished last line is read as a prefix.
    prompt = "Set up the environment:\n$ pip install"
    for label, idx in [("T", T), ("R", R)]:
        proc = TrustConstrainedLogitsProcessor(tok, idx)
        enc = tok(prompt, return_tensors="pt")
        t = time.perf_counter()
        gens = model.generate(**enc, do_sample=True, max_new_tokens=16, num_return_sequences=n, top_k=0,
                              logits_processor=LogitsProcessorList([proc]), pad_token_id=tok.eos_token_id)
        dt = time.perf_counter() - t
        auto = SlotAutomaton(idx)
        viol = slots = 0
        for g in gens:
            text = prompt + tok.decode(g[enc["input_ids"].shape[1]:], skip_special_tokens=True)
            lines = text.split("\n"); bad = False
            for k, line in enumerate(lines):
                for m in INSTALL_RE.finditer(line):
                    slots += 1
                    if auto._run(SlotState(ARGSTART), line[m.end():] + ("\n" if k < len(lines) - 1 else "")) is None:
                        bad = True
            viol += bad
        out[f"boundary|{label}"] = {"samples": n, "violations": viol, "install_slots": slots,
                                    "constrained_steps": proc.n_constrained_steps,
                                    "ms_per_constrained_step": 1000 * dt / max(1, proc.n_constrained_steps),
                                    "example": text[len(prompt):][:80]}
        print(vocab, "boundary", label, out[f"boundary|{label}"], flush=True)
    # mask-only timing at realistic states (no model): 200 states
    proc = TrustConstrainedLogitsProcessor(tok, R)
    ts = []
    for name in [m["name"] for m in meta[:200]]:
        text = "$ pip install " + name[: max(1, len(name) // 2)]
        t = time.perf_counter(); proc.mask_for_text(text); ts.append(time.perf_counter() - t)
    out["mask_ms_median_R"] = 1000 * statistics.median(ts)
    out["mask_ms_p95_R"] = 1000 * sorted(ts)[int(0.95 * len(ts))]
    res[str(vocab)] = out

def main():
    ddir, outp = sys.argv[1], sys.argv[2]
    n = int(sys.argv[3]) if len(sys.argv) > 3 else 200
    top = json.load(open(f"{ddir}/top-pypi.json"))["rows"]
    T = NameIndex([r["project"] for r in top[:15000]])
    R = NameIndex(load_pypi_simple(f"{ddir}/pypi_simple.json"))
    res = {}
    for vocab in [4000, 32000]:
        run(ddir, n, vocab, T, R, res)
    json.dump(res, open(outp, "w"), indent=1)

if __name__ == "__main__":
    main()
