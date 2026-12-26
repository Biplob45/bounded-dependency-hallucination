"""Batched sampling and exact scoring for the character-level proxy model, with optional
slot-automaton masking.  Records, per generated line, the quantities used by the paper:
escape masses beta_t (probability mass the automaton rejects at step t, at temperature tau),
the logit margin Delta_t, and the number of rejected tokens b_t."""
import math
import numpy as np
import torch
from .constrained import SlotAutomaton, SlotState, ARGSTART


class MaskCache:
    def __init__(self, automaton: SlotAutomaton, itos):
        self.a, self.itos = automaton, itos
        self.cache = {}

    def mask(self, st: SlotState):
        """bool tensor over vocab: True = allowed.  Also returns successor states."""
        if st in self.cache:
            return self.cache[st]
        allowed = torch.zeros(len(self.itos), dtype=torch.bool)
        succ = [None] * len(self.itos)
        for i, ch in enumerate(self.itos):
            if i == 0:
                continue                      # PAD is never part of a line
            ns = self.a.step(st, ch)
            if ns is not None:
                allowed[i] = True; succ[i] = ns
        self.cache[st] = (allowed, succ)
        return allowed, succ


def left_pad(batch_ids):
    L = max(len(x) for x in batch_ids)
    ids = torch.zeros(len(batch_ids), L, dtype=torch.long)
    att = torch.zeros(len(batch_ids), L, dtype=torch.long)
    for j, x in enumerate(batch_ids):
        ids[j, L - len(x):] = torch.tensor(x); att[j, L - len(x):] = 1
    return ids, att


@torch.no_grad()
def sample_lines(model, tok, prompts, tau, mode_cache=None, track_cache=None, max_len=48,
                 batch=512, seed=0):
    """Sample one line per prompt (until '\n').  mode_cache: MaskCache that *constrains* decoding
    (None = unconstrained).  track_cache: MaskCache whose rejection mass beta_t is *recorded*
    along the path (used for the certification identity).  Returns list of dicts."""
    g = torch.Generator().manual_seed(seed)
    out = []
    nl = tok.nl_id
    for b0 in range(0, len(prompts), batch):
        P = prompts[b0:b0 + batch]
        ids, att = left_pad([tok.encode(p) for p in P])
        pos = (att.cumsum(1) - 1).clamp(min=0)
        res = model(input_ids=ids, attention_mask=att, position_ids=pos, use_cache=True)
        past, logits = res.past_key_values, res.logits[:, -1, :]
        n = len(P)
        cstate = [SlotState(ARGSTART)] * n
        tstate = [SlotState(ARGSTART)] * n
        lines = [""] * n
        done = [False] * n
        logs = [dict(beta=[], margin=[], b=[]) for _ in range(n)]
        last_pos = pos[:, -1]
        for t in range(max_len):
            lg = logits.float()
            for j in range(n):
                if done[j]:
                    continue
                if track_cache is not None:
                    allowed, _ = track_cache.mask(tstate[j])
                    pr = torch.softmax(lg[j] / tau, -1)
                    beta = float(pr[~allowed].sum())
                    dis = lg[j][~allowed]
                    margin = float(lg[j][allowed].max() - dis.max()) if len(dis) else math.inf
                    logs[j]["beta"].append(beta); logs[j]["margin"].append(margin)
                    logs[j]["b"].append(int((~allowed).sum()))
                if mode_cache is not None:
                    allowed, _ = mode_cache.mask(cstate[j])
                    lg[j][~allowed] = -math.inf
            probs = torch.softmax(lg / tau, -1)
            probs[done] = 0; probs[done, nl] = 1
            nxt = torch.multinomial(probs, 1, generator=g).squeeze(1)
            for j in range(n):
                if done[j]:
                    continue
                c = int(nxt[j]); ch = tok.itos[c]
                if mode_cache is not None:
                    cstate[j] = mode_cache.mask(cstate[j])[1][c]
                if track_cache is not None:
                    tstate[j] = track_cache.mask(tstate[j])[1][c] or tstate[j]
                if c == nl:
                    done[j] = True
                else:
                    lines[j] += ch
            if all(done):
                break
            att = torch.cat([att, torch.ones(n, 1, dtype=torch.long)], 1)
            last_pos = last_pos + 1
            res = model(input_ids=nxt.unsqueeze(1), attention_mask=att, position_ids=last_pos.unsqueeze(1),
                        past_key_values=past, use_cache=True)
            past, logits = res.past_key_values, res.logits[:, -1, :]
        for j in range(n):
            rec = {"line": lines[j], "finished": done[j]}
            if track_cache is not None:
                rec.update(logs[j])
            out.append(rec)
    return out


def first_name(line):
    import re
    m = re.match(r"\s*([A-Za-z0-9._-]+)", line)
    return m.group(1) if m else ""


def accepted(automaton: SlotAutomaton, line: str, finished=True):
    """True iff the emission is in L_T (paper, Sec. IV): no prefix reaches the reject state.
    A finished line is checked together with its newline.  A line cut off by the length budget
    is in L_T if none of its prefixes was rejected; by assumption A-term it is discarded, never
    executed, and it is counted separately as truncated."""
    st = SlotState(ARGSTART)
    for ch in line + ("\n" if finished else ""):
        st = automaton.step(st, ch)
        if st is None:
            return False
    return True


@torch.no_grad()
def exact_line_prob(model, tok, prompts, lines, caches, tau=1.0, batch=128):
    """Exact log-probability of emitting `line + '\n'` after each prompt, unconstrained and under
    each MaskCache in `caches` (dict name->cache).  Returns list of dict name->logprob
    (-inf if the constrained decoder cannot emit the line).  Uses Gamma(x)=prod 1/Z_t."""
    res = []
    for b0 in range(0, len(prompts), batch):
        P, Ls = prompts[b0:b0 + batch], lines[b0:b0 + batch]
        seqs = [tok.encode(p) + tok.encode(l + "\n") for p, l in zip(P, Ls)]
        ids, att = left_pad(seqs)
        pos = (att.cumsum(1) - 1).clamp(min=0)
        lg = model(input_ids=ids, attention_mask=att, position_ids=pos).logits.float() / tau
        lp = torch.log_softmax(lg, -1)
        T = ids.shape[1]
        for j, (p, l) in enumerate(zip(P, Ls)):
            k = len(tok.encode(l + "\n"))
            tgt = ids[j, T - k:]
            steps = lp[j, T - k - 1:T - 1]               # predictive dists for the k target chars
            base = float(steps.gather(1, tgt.unsqueeze(1)).sum())
            rec = {"unconstrained": base}
            for name, cache in caches.items():
                st = SlotState(ARGSTART); total = 0.0; ok = True
                for t in range(k):
                    allowed, succ = cache.mask(st)
                    c = int(tgt[t])
                    if not allowed[c]:
                        ok = False; break
                    logZ = float(torch.logsumexp(steps[t][allowed], 0))
                    total += float(steps[t][c]) - logZ
                    st = succ[c]
                rec[name] = total if ok else -math.inf
            res.append(rec)
    return res
