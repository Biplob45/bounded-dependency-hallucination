"""Character-level proxy code-assistant LM used for the small-scale experiments.

It is a GPT-2-architecture transformer trained from scratch (no pretrained weights) to map a
natural-language task description (the PyPI summary of a real package, optionally with a
README/comment snippet) to a `pip install <name>` line.  Because tokens are single characters,
every name has a unique tokenisation, so p(x|c), the per-step escape mass beta_t and the
amplification factor Gamma(x) of the paper can be computed *exactly*.
This is a proxy for an LLM, not an LLM; the paper labels all its numbers accordingly."""
import json, math, random
import torch
from transformers import GPT2Config, GPT2LMHeadModel

CHARS = [chr(i) for i in range(32, 127)] + ["\n"]
PAD = "\x00"


class CharTokenizer:
    def __init__(self):
        self.itos = [PAD] + CHARS
        self.stoi = {c: i for i, c in enumerate(self.itos)}
        self.pad_id = 0
        self.nl_id = self.stoi["\n"]

    def __len__(self):
        return len(self.itos)

    def encode(self, s):
        return [self.stoi.get(c, self.stoi["?"]) for c in s]

    def decode(self, ids, **kw):
        return "".join(self.itos[i] for i in ids if i != 0)


TRAIN_TEMPLATES = [
    "Docs: install it with `pip install {n}`.",
    "README: this project depends on {n}.",
    "# requires: {n}",
]
SEP = "\n$ pip install "


def make_prompt(summary, snippet=None):
    s = summary.strip().replace("\n", " ")[:100]
    ctx = f"### Task: {s}\n"
    if snippet:
        ctx += snippet.strip() + "\n"
    return ctx + SEP.lstrip("\n")


def build_examples(meta, rng, p_snip=0.35, p_distract=0.10, all_names=None):
    ex = []
    for m in meta:
        snippet = None
        r = rng.random()
        if r < p_snip:
            snippet = rng.choice(TRAIN_TEMPLATES).format(n=m["name"])
        elif r < p_snip + p_distract and all_names:
            snippet = "See also " + rng.choice(all_names) + "."
        ex.append(make_prompt(m["summary"], snippet) + m["name"] + "\n")
    return ex


def new_model(vocab_size, n_layer=6, n_embd=256, n_head=8, n_positions=320):
    cfg = GPT2Config(vocab_size=vocab_size, n_positions=n_positions, n_embd=n_embd,
                     n_layer=n_layer, n_head=n_head, bos_token_id=0, eos_token_id=0,
                     resid_pdrop=0.1, embd_pdrop=0.1, attn_pdrop=0.1)
    return GPT2LMHeadModel(cfg)
