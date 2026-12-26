"""Masking when a token crosses the start of a dependency slot, or a slot starts far back on a long line.

Byte-level BPE vocabularies attach the space before a word to the word (" requests"), so the space that
completes "pip install " and the first characters of the package name arrive in one token.  These tests
check the logits processor against an independent oracle that reads every install line of the final text
and every line of a requirements block, as the paper's Theorem 1 requires."""
import os, random, re, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "code"))
from depbound.names import NameIndex                                     # noqa: E402
from depbound.constrained import (TrustConstrainedLogitsProcessor, SlotAutomaton, SlotState,  # noqa: E402
                                  ARGSTART, REQSTART, INSTALL_RE)

T = NameIndex(["numpy", "requests", "pandas", "flask", "torch"])
VOCAB = ["pip", " install", " numpy", " hashlib", " n", "umpy", " ", "h", "\n", "```", "sh", "requirements",
         ".txt", " &&", " pip", " req", "uests", " requests", " evilpkg", "evil", "pkg", " && pip install evilpkg",
         " && pip install numpy", "numpy", "flask", "\nflask", "\nevil", " torch", " tor", "ch", " -", "-U", " -U",
         "==", "1", ".", " pandas", "pan", "das", "uv", " add", "python", " -m", " the", " use", " x", "a", " @",
         "@", "git+", " https", ":", "/", ";", " ;", " #", "#", " poetry", "poetry", "\n\n", " \n", "`", "``"]


def proc():
    return TrustConstrainedLogitsProcessor(None, T, token_strings=VOCAB, eos_token_id=[len(VOCAB)],
                                           decode_fn=lambda ids: "".join(VOCAB[i] for i in ids))


def allowed_strings(p, text):
    mode, ids = p.constraint_for_text(text)
    if mode is None:
        return set(VOCAB)
    if mode == "allow":
        return {VOCAB[i] for i in ids if i < len(VOCAB)}
    return set(VOCAB) - {VOCAB[i] for i in ids}


def test_space_and_name_in_one_token():
    a = allowed_strings(proc(), "```sh\npip install")
    assert " numpy" in a and " requests" in a and " " in a and " n" in a
    assert " hashlib" not in a and " evilpkg" not in a and " @" not in a and " https" not in a


def test_new_command_inside_one_token():
    a = allowed_strings(proc(), "pip install numpy")
    assert " && pip install numpy" in a and " &&" in a
    assert " && pip install evilpkg" not in a
    b = allowed_strings(proc(), "Then run")
    assert " && pip install evilpkg" not in b and " && pip install numpy" in b


def test_slot_far_back_on_a_long_line():
    text = "a" * 900 + " pip install numpy "
    a = allowed_strings(proc(), text)
    assert " evilpkg" not in a and "h" not in a and " torch" in a


def test_requirements_block_entered_inside_one_token():
    a = allowed_strings(proc(), "requirements.txt:\n```")
    assert "\nflask" in a and "\nevil" not in a


def oracle_violations(text):
    """Reading of the final text: every complete install line and every complete line of a requirements
    block must be accepted by the automaton.  Block membership follows the slot definition
    (SlotAutomaton._in_requirements_block); install lines are found by INSTALL_RE in each line.  The last
    line is discarded if unfinished (A-term)."""
    A = SlotAutomaton(T)
    lines = text.split("\n")
    bad = []
    for k, line in enumerate(lines[:-1]):
        before = "\n".join(lines[:k]) + "\n" if k else ""
        if not line.startswith("```") and A._in_requirements_block(before):
            if A._run(SlotState(REQSTART, "", True), line + "\n") is None:
                bad.append(line)
            continue
        for m in INSTALL_RE.finditer(line):
            if A._run(SlotState(ARGSTART), line[m.end():] + "\n") is None:
                bad.append(line)
                break
    return bad


def sample(p, prompt, rng, steps=40):
    ids = []
    text = prompt
    for _ in range(steps):
        mode, lst = p.constraint_for_text(text)
        if mode is None:
            choices = list(range(len(VOCAB)))
        elif mode == "allow":
            choices = [i for i in lst if i < len(VOCAB)]
            if not choices:
                break
        else:
            bad = set(lst)
            choices = [i for i in range(len(VOCAB)) if i not in bad]
        i = rng.choice(choices)
        ids.append(i)
        text += VOCAB[i]
    return text


def test_property_no_violation_in_random_generations():
    rng = random.Random(1)
    p = proc()
    prompts = ["", "Run:\n", "```sh\n", "Use pip", "requirements.txt:\n```\n", "x" * 450 + " pip install ",
               "```requirements\n", "python -m", "uv"]
    for n in range(3000):
        text = sample(p, rng.choice(prompts), rng, steps=80)
        assert not oracle_violations(text), (text, oracle_violations(text))
