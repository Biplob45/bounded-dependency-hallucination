"""Trust-constrained decoding of package names.

A small deterministic automaton tracks whether the decoder is inside a *dependency slot*
(an argument of `pip install` / `uv pip install` / `uv add` / `poetry add` / `pipx install`,
or a line of a fenced requirements block).  Inside a slot, a token is allowed only if, after
appending its characters, every package name being written is still a prefix of some name in
the trusted index T, and a name may only be terminated when it is a complete member of T.
Install options that redirect resolution (alternate indexes, find-links, URLs, VCS, paths)
are masked as well.  Theorem 1 of the paper (soundness + non-blocking) is about exactly this
automaton.

The joint depth-first search walks a character trie of the vocabulary's token strings and
prunes as soon as the name automaton rejects, so the cost per constrained step is
proportional to the number of *consistent* token-trie nodes, not to |V|.
"""
import re
from dataclasses import dataclass
from typing import List, Optional

from .names import NameIndex, norm_char_step

INSTALL_RE = re.compile(
    r"(?:^|[\s`$>(;&|])(?:pip3?|python3?\s+-m\s+pip|uv\s+pip|pipx)\s+install\s"
    r"|(?:^|[\s`$>(;&|])(?:uv|poetry)\s+add\s")
SPEC_CHARS = set("[]=<>!~;,@*")
WS = set(" \t")
# Install options.  pip reads options with optparse, which also accepts unambiguous prefixes of long
# options ("--index-u"), clusters of short options ("-qi URL") and attached values ("-iURL").  Rather
# than mirror those rules, the automaton admits option words only from an explicit allow-list, written
# out in full and separated by whitespace.  Everything else that starts with '-' is masked, including
# every way of writing an index, find-links or trusted-host option.
BYPASS_OPTS = ("-i", "--index-url", "--extra-index-url", "-f", "--find-links",
               "--trusted-host", "--no-index", "--index", "--default-index", "--source", "--pip-args")
FLAG_OPTS = ("-U", "--upgrade", "-q", "--quiet", "-v", "--verbose", "-I", "--ignore-installed",
             "--user", "--pre", "--no-deps", "--force-reinstall", "--no-cache-dir", "--dry-run",
             "--break-system-packages", "--no-build-isolation", "--isolated", "--compile", "--no-compile",
             "--no-warn-script-location", "--disable-pip-version-check", "--require-hashes",
             "--dev", "--all-extras", "--system")
VALUE_OPTS = ("-r", "--requirement", "-c", "--constraint", "-t", "--target", "--prefix", "--root",
              "--python-version", "--platform")
EDIT_OPTS = ("-e", "--editable")                 # only "-e ." / "--editable ." (the current project)
ALLOWED_OPTS = FLAG_OPTS + VALUE_OPTS + EDIT_OPTS
_OPT_PREFIXES = {o[:k] for o in ALLOWED_OPTS for k in range(1, len(o) + 1)}
# characters of an option value (a local file or directory name, a version, a platform tag);
# no ':' (URL schemes), '@', quotes, '$' or redirection characters
VALUE_CHARS = set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._-/+=,")
QUOTES = set("'\"")
CMD_END = set("&|;`)")
FORBIDDEN_ARG_STARTS = ("git+", "hg+", "svn+", "bzr+", "http:", "https:", "file:", "/",
                        "~", "..", "./")

# modes
FREE, ARGSTART, NAME, SPEC, OPTION, VALUE, REQSTART, DOT, EDITARG, COMMENT = range(10)


@dataclass(frozen=True)
class SlotState:
    mode: int
    prefix: str = ""      # normalised name prefix (NAME mode) or option text (OPTION mode)
    in_req_block: bool = False


class SlotAutomaton:
    """Deterministic automaton over characters.  `step` returns the next state or None
    (reject).  Rejection only happens inside dependency slots."""

    def __init__(self, index: NameIndex, block_bypass=True):
        self.index = index
        self.block_bypass = block_bypass

    # --- state from text -------------------------------------------------------------
    def state_from_text(self, text: str) -> SlotState:
        """Recover the automaton state at the end of `text` (prompt + generated so far)."""
        # requirements fenced block?
        in_block = self._in_requirements_block(text)
        line_start = text.rfind("\n") + 1
        line = text[line_start:]
        if in_block and not line.startswith("`"):
            st = SlotState(REQSTART, "", True)
            return self._run(st, line, reject_ok=True)
        m = None
        for m in INSTALL_RE.finditer(line):
            pass
        if m is None:
            return SlotState(FREE)
        st = SlotState(ARGSTART)
        return self._run(st, line[m.end():], reject_ok=True)

    @staticmethod
    def _in_requirements_block(text: str) -> bool:
        fences = [m.start() for m in re.finditer(r"^```", text, flags=re.M)]
        if len(fences) % 2 == 0:
            return False                      # not inside an open fence
        last = fences[-1]
        header = text[max(0, text.rfind("\n", 0, max(0, last - 1)) + 1): text.find("\n", last) if text.find("\n", last) != -1 else len(text)]
        before = text[max(0, last - 200): last].lower()
        return "requirements" in header.lower() or "requirements.txt" in before[-80:]

    def _run(self, st, s, reject_ok=False):
        for ch in s:
            nxt = self.step(st, ch)
            if nxt is None:
                if reject_ok:              # text already outside the language: stop constraining
                    return SlotState(FREE)
                return None
            st = nxt
        return st

    # --- single-character transition ---------------------------------------------
    def step(self, st: SlotState, ch: str) -> Optional[SlotState]:
        idx = self.index
        if st.mode == FREE:
            return st
        if ch == "\n":
            if st.mode == NAME and not idx.is_name(st.prefix):
                return None
            if st.mode == OPTION and (not self._option_ok(st.prefix) or st.prefix in VALUE_OPTS
                                      or st.prefix in EDIT_OPTS):
                return None
            if st.mode in (EDITARG,) or (st.mode == VALUE and not st.prefix):
                return None                             # an option is missing its value
            return SlotState(REQSTART, "", True) if st.in_req_block else SlotState(FREE)
        if st.mode in (ARGSTART, REQSTART):
            if ch in WS or ch in "'\"":
                return st
            if st.mode == REQSTART and ch == "#":
                return SlotState(COMMENT, "", st.in_req_block)  # comment: free until newline
            if ch == "`" and st.mode == REQSTART and st.prefix == "":
                return SlotState(FREE)                  # closing fence
            if st.mode == REQSTART and st.prefix == "after":
                if ch in SPEC_CHARS and ch != "@":
                    return SlotState(SPEC, "", True)    # "name ; marker", "name >=1"
                return None                             # a second word on a requirement line
            if ch == "-" and st.mode == ARGSTART:
                return SlotState(OPTION, "-", st.in_req_block)
            if ch == "." and st.mode == ARGSTART:
                return SlotState(DOT, ".", st.in_req_block)    # bare "." = current project ("pip install -e .")
            p = norm_char_step("", ch)
            if p is not None:
                return SlotState(NAME, p, st.in_req_block) if idx.is_prefix(p) else None
            if ch in CMD_END and st.mode == ARGSTART:
                return SlotState(FREE)                  # shell command ends
            return None                                 # URL/path/other spec starts are rejected
        if st.mode == NAME:
            if ch in QUOTES:
                return st                               # shell quote removal: "torch'vision'" is one word
            if ch in WS or ch in SPEC_CHARS:
                if not idx.is_name(st.prefix):
                    return None
                if ch in WS:
                    if st.in_req_block:
                        return SlotState(REQSTART, "after", True)   # only a specifier, marker or comment may follow
                    return SlotState(ARGSTART, "", False)
                if ch == "@" and self.block_bypass:
                    return None                         # PEP 508 direct reference: name @ URL
                return SlotState(SPEC, "", st.in_req_block)
            p = norm_char_step(st.prefix, ch)
            if p is None:
                if ch in "&|`)" and idx.is_name(st.prefix) and not st.in_req_block:
                    return SlotState(FREE)
                return None
            return SlotState(NAME, p, st.in_req_block) if idx.is_prefix(p) else None
        if st.mode == SPEC and st.in_req_block:
            # a requirements-file line holds one requirement: the rest of the line is its specifier or
            # environment marker.  No URL (':' or '@') and no per-line option words ("numpy --find-links x").
            if ch in WS:
                return SlotState(SPEC, "w", True)
            if ch == "#" and st.prefix == "w":
                return SlotState(COMMENT, "", True)
            if self.block_bypass and (ch in ":@" or (ch == "-" and st.prefix == "w")):
                return None
            return SlotState(SPEC, "", True)
        if st.mode == SPEC:
            if ch in WS:
                return SlotState(REQSTART if st.in_req_block else ARGSTART, "", st.in_req_block)
            if ch == "@" and self.block_bypass:
                return None
            return st
        if st.mode == OPTION:
            word = st.prefix
            if ch in WS or ch in CMD_END:
                if not self._option_ok(word):
                    return None
                if ch in CMD_END:
                    return None if word in VALUE_OPTS or word in EDIT_OPTS else SlotState(FREE)
                if word in VALUE_OPTS:
                    return SlotState(VALUE, "", st.in_req_block)
                if word in EDIT_OPTS:
                    return SlotState(EDITARG, "", st.in_req_block)
                return SlotState(ARGSTART, "", st.in_req_block)
            nxt = word + ch
            if not self.block_bypass:
                return SlotState(OPTION, nxt, st.in_req_block)
            return SlotState(OPTION, nxt, st.in_req_block) if nxt in _OPT_PREFIXES else None
        if st.mode == EDITARG:
            if ch in WS:
                return st
            if ch == ".":
                return SlotState(DOT, ".", st.in_req_block)
            return None
        if st.mode == DOT:
            # only the bare "." is allowed; "./x", "../x" and ".x" are paths outside T
            if ch in WS:
                return SlotState(ARGSTART, "", st.in_req_block)
            if ch in CMD_END:
                return SlotState(FREE)
            return None
        if st.mode == VALUE:
            if ch in WS:
                return st if not st.prefix else SlotState(ARGSTART, "", st.in_req_block)
            if st.prefix and ch in CMD_END:
                return SlotState(FREE)
            if ch in VALUE_CHARS or not self.block_bypass:
                return SlotState(VALUE, st.prefix + ch, st.in_req_block)
            return None
        if st.mode == COMMENT:
            return st
        return st

    def _option_ok(self, opt: str) -> bool:
        """An option word is admitted only if it is written out in full and is on the allow-list."""
        if not self.block_bypass:
            return True
        return opt in ALLOWED_OPTS

    def accepts_eos(self, st: SlotState) -> bool:
        if st.mode == NAME:
            return self.index.is_name(st.prefix)
        if st.mode == OPTION:
            return self._option_ok(st.prefix) and st.prefix not in VALUE_OPTS and st.prefix not in EDIT_OPTS
        if st.mode == EDITARG or (st.mode == VALUE and not st.prefix):
            return False
        return True

    def constrained(self, st: SlotState) -> bool:
        return st.mode != FREE


class TokenTrie:
    """Character trie over token strings; node = dict(char -> child) with '$ids' list."""

    def __init__(self, token_strings: List[str]):
        self.root = {}
        self.empty_ids = []
        for i, s in enumerate(token_strings):
            if s is None or s == "":
                self.empty_ids.append(i)
                continue
            node = self.root
            for ch in s:
                node = node.setdefault(ch, {})
            node.setdefault("$ids", []).append(i)

    def allowed(self, automaton: SlotAutomaton, st: SlotState) -> List[int]:
        out = []
        stack = [(self.root, st)]
        while stack:
            node, s = stack.pop()
            for ch, child in node.items():
                if ch == "$ids":
                    continue
                ns = automaton.step(s, ch)
                if ns is None:
                    continue
                if "$ids" in child:
                    out.extend(child["$ids"])
                stack.append((child, ns))
        return out


def hf_token_strings(tokenizer):
    """Token surface strings for a HuggingFace tokenizer (tokens that do not decode to clean
    text, e.g. partial UTF-8 bytes, map to None and are never allowed inside slots)."""
    out = []
    for i in range(len(tokenizer)):
        s = tokenizer.decode([i], clean_up_tokenization_spaces=False)
        out.append(None if "�" in s else s)
    return out


# ---------------------------------------------------------------------------------------------
# Trigger completion inside a token.  The automaton enters a slot when a line ends with an install
# command and one whitespace character ("pip install ").  A token may carry that whitespace character
# together with the first characters of the argument (" requests" in byte-level BPE vocabularies), or
# leave a slot and start a new command within one token (" && pip install x").  Masking must therefore
# check such tokens from free text too, character by character, as delta*(sigma(x), str(v)) does in
# the paper.  The helpers below do this exactly for every token that could complete a trigger.

_CANON_TRIGGERS = ("pip install ", "pip3 install ", "pipx install ", "python -m pip install ",
                   "python3 -m pip install ", "uv pip install ", "uv add ", "poetry add ")
_BOUNDARY = set(" \t\n`$>(;&|")


def trigger_next_chars(line: str) -> set:
    """The characters that can continue an install trigger whose first word starts inside `line` (the
    current line, without its newline); ' ' stands for any whitespace.  Empty if no trigger is pending.
    Over-approximates when the line is longer than the window (its start is treated as a word boundary)."""
    t = re.sub(r"\s+", " ", line[-64:])
    nxt = set()
    for k in range(1, min(len(t), 24) + 1):
        start = len(t) - k
        suf = t[start:]
        if start > 0 and t[start - 1] not in _BOUNDARY:
            continue
        for c in _CANON_TRIGGERS:
            if c.startswith(suf) and c != suf:
                nxt.add(c[len(suf)])
                if suf.endswith(" "):
                    nxt.add(" ")                     # \s+ admits further whitespace
    return nxt


def trigger_pending(line: str) -> bool:
    return bool(trigger_next_chars(line))


try:                                   # subclass HF's base class when transformers is present
    from transformers import LogitsProcessor as _LPBase
except Exception:                      # pragma: no cover
    _LPBase = object


class TrustConstrainedLogitsProcessor(_LPBase):
    """HuggingFace-compatible logits processor (callable(input_ids, scores) -> scores).

    tokenizer: HF tokenizer (used to decode the running text);
    token_strings: per-id surface strings (see hf_token_strings);
    index: NameIndex of the trusted set T;  eos_token_id: int or list.

    The automaton state is recovered from the whole decoded text (prompt and generation), so a slot
    that starts far back on a long line, or a fence opened long ago, is still seen.  At each step the
    processor either allows a list of tokens (inside a slot) or blocks a list of tokens (in free text:
    the tokens that would complete an install trigger and then write a rejected argument).
    Counters `n_constrained_steps` and `n_calls` support overhead reporting."""

    def __init__(self, tokenizer, index: NameIndex, token_strings=None, eos_token_id=None,
                 tail_chars=None, block_bypass=True, decode_fn=None, cache_size=4096):
        self.tok = tokenizer
        self.decode_fn = decode_fn or (lambda ids: tokenizer.decode(ids, skip_special_tokens=True,
                                                                     clean_up_tokenization_spaces=False))
        self.automaton = SlotAutomaton(index, block_bypass=block_bypass)
        strings = token_strings if token_strings is not None else hf_token_strings(tokenizer)
        self.strings = list(strings)
        self.trie = TokenTrie(self.strings)
        eos = eos_token_id if eos_token_id is not None else getattr(tokenizer, "eos_token_id", None)
        self.eos_ids = [] if eos is None else (list(eos) if isinstance(eos, (list, tuple)) else [eos])
        self.tail_chars = tail_chars      # None: decode the whole sequence (recommended)
        self.n_constrained_steps = 0
        self.n_calls = 0
        self.cache_size = cache_size
        self._cache = {}
        # token classes that can complete a trigger or enter a requirements block from free text
        self.first_ids = {}
        for i, x in enumerate(self.strings):
            if x:
                self.first_ids.setdefault(" " if x[0].isspace() else x[0], []).append(i)
        self.selftrig_ids = [i for i, x in enumerate(self.strings)
                             if x and (INSTALL_RE.search("\n" + x) or INSTALL_RE.search("a" + x))]
        self.nl_ids = [i for i, x in enumerate(self.strings) if x and re.search(r"\n[^\s]", x)]

    # --- exact checks of characters that follow free text ------------------------------------
    def _strict(self, st, s):
        return self.automaton._run(st, s, reject_ok=False) is not None

    def _free_rest_ok(self, ctx: str, rest: str) -> bool:
        """Characters `rest` appended to text `ctx` whose state is free: reject if they complete an
        install trigger or enter a requirements block and then write an argument the automaton rejects."""
        line = "\n" + ctx[ctx.rfind("\n") + 1:]
        L = line[-80:]
        joined = L + rest
        for m in INSTALL_RE.finditer(joined):
            if m.end() > len(L):
                if not self._strict(SlotState(ARGSTART), joined[m.end():]):
                    return False
        starts = [j + 1 for j, ch in enumerate(rest) if ch == "\n" and j + 1 < len(rest)]
        if ctx.endswith("\n") and rest:
            starts.insert(0, 0)
        for j in starts:
            if not rest[j:].startswith("`") and self.automaton._in_requirements_block(ctx + rest[:j]):
                if not self._strict(SlotState(REQSTART, "", True), rest[j:]):
                    return False
        return True

    def _allowed_in_slot(self, text: str, st: SlotState) -> List[int]:
        """Joint walk of the token trie and the automaton.  If a token leaves the slot part-way
        (newline, '&&', ';', closing fence), its remaining characters are checked as free text."""
        out = []
        stack = [(self.trie.root, st, "")]
        while stack:
            node, s, pref = stack.pop()
            for ch, child in node.items():
                if ch == "$ids":
                    continue
                ns = self.automaton.step(s, ch)
                if ns is None:
                    continue
                if ns.mode == FREE:
                    ctx = text + pref + ch
                    sub = [(child, len(pref) + 1)]
                    while sub:
                        nd, d = sub.pop()
                        for i in nd.get("$ids", []):
                            if self._free_rest_ok(ctx, self.strings[i][d:]):
                                out.append(i)
                        for c2, ch2 in nd.items():
                            if c2 != "$ids":
                                sub.append((ch2, d))
                    continue
                if "$ids" in child:
                    out.extend(child["$ids"])
                stack.append((child, ns, pref + ch))
        return out

    def _blocked_in_free(self, text: str, in_block: bool) -> List[int]:
        line = text[text.rfind("\n") + 1:]
        cand = set(self.selftrig_ids)
        for c in trigger_next_chars(line):
            cand.update(self.first_ids.get(c, ()))
        if in_block or line.startswith("`") or line == "":
            cand.update(self.nl_ids)
        return sorted(i for i in cand if not self._free_rest_ok(text, self.strings[i]))

    def constraint_for_text(self, text):
        """(None, None) if nothing is masked; ('allow', ids) inside a slot; ('block', ids) in free text
        when some tokens would enter a slot with a rejected argument."""
        if self.tail_chars:
            text = text[-self.tail_chars:]
        st = self.automaton.state_from_text(text)
        line = text[text.rfind("\n") + 1:]
        in_block = (not self.automaton.constrained(st)) and self.automaton._in_requirements_block(text)
        key = (st, in_block, text[-200:] if line.startswith("`") else line[-80:])
        hit = self._cache.get(key)
        if hit is not None:
            return hit
        if self.automaton.constrained(st):
            allowed = self._allowed_in_slot(text, st)
            if self.automaton.accepts_eos(st):
                allowed.extend(self.eos_ids)
            res = ("allow", allowed)
        else:
            bad = self._blocked_in_free(text, in_block)
            res = ("block", bad) if bad else (None, None)
        if len(self._cache) > self.cache_size:
            self._cache.clear()
        self._cache[key] = res
        return res

    def mask_for_text(self, text):
        """Allowed token ids, or None if every token is allowed."""
        mode, ids = self.constraint_for_text(text)
        if mode is None:
            return None
        if mode == "allow":
            return ids
        bad = set(ids)
        return [i for i in range(len(self.strings)) if i not in bad]

    def __call__(self, input_ids, scores):
        import torch
        self.n_calls += 1
        for b in range(input_ids.shape[0]):
            ids = input_ids[b].tolist()
            text = self.decode_fn(ids if not self.tail_chars else ids[-self.tail_chars:])
            mode, lst = self.constraint_for_text(text)
            if mode is None:
                continue
            self.n_constrained_steps += 1
            if mode == "allow":
                if not lst:
                    raise RuntimeError("empty mask: non-blocking assumption (A2) violated")
                mask = torch.full_like(scores[b], float("-inf"))
                mask[torch.tensor(lst, device=scores.device)] = 0.0
                scores[b] = scores[b] + mask
            else:
                scores[b, torch.tensor(lst, device=scores.device)] = float("-inf")
        return scores
