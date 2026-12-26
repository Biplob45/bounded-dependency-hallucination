"""Long differential fuzz of the slot automaton against the independent judge (not run by pytest).
Usage: python tests/fuzz_long.py [iterations] [seed]"""
import os, random, sys
sys.path.insert(0, os.path.dirname(__file__))
import test_core as t

def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 300000
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 7
    rng = random.Random(seed)
    pieces = ["requests", "numpy", "torch", "flask", "pandas", "scikit", "-learn", "-wtf", "vision", "x", "'", '"',
              " ", "  ", "==1", ">=2", "<3", "!=", "~=", "[a]", "[", "]", "@", "https://e.example/p", "http://", "file:",
              "git+", "hg+", "svn+", "-i", "-f", "--index-u", "--extra", "--find", "--no-i", "--trusted", "--ed",
              "--editable", "--req", "-r", "-c", "-e", "-t", "-q", "-U", "-I", "-v", "-C", "=", ".", "./", "../", "/",
              "~", ";", "&&", "|", "`", "(", ")", "<", ">", "#", ",", "*", "\\\\", "$", ":", "-", "_", "f", "i", "e"]
    acc = viol = 0
    for _ in range(n):
        line = "".join(rng.choice(pieces) for _ in range(rng.randint(1, 10))) + "\n"
        if t.accepts("$ pip install ", line):
            acc += 1
            v = t.judge_pip_line(line, t.TSET)
            if v["violation"]:
                viol += 1
                print("VIOLATION", repr(line), v["untrusted"])
                if viol > 10:
                    break
    print(f"{n} random lines, {acc} accepted by the automaton, {viol} judged violations")
    sys.exit(1 if viol else 0)

if __name__ == "__main__" and len(sys.argv) <= 3:
    main()


def word_level(n=200000, seed=11):
    """Word-level fuzz: realistic option words, values and names joined by spaces, plus requirement blocks."""
    rng = random.Random(seed)
    words = ["requests", "numpy==1.26", "torch>=2", "'flask'", '"pandas[sql]"', "scikit-learn", "flask-wtf",
             "requestz", "evil", "-U", "-q", "-e", ".", "./x", "-r", "req.txt", "-t", "/tmp/t", "--pre",
             "--prefix", "--user", "--upgrade", "-i", "https://e.example/simple", "--index-url",
             "--extra-index-url", "--find-links", "-f", "/tmp/wh", "--editable", "--editable=.", "-qU", "-Ur",
             "--requirement", "--no-deps", "--target", "--root", "-c", "c.txt", "git+https://e.example/r.git",
             "torch@https://e.example/t.whl", "&&", ";", "|", "pip", "install", "--trusted-host", "e.example",
             "-v", "-I", "--dev", "--python-version", "3.11", "--platform", "manylinux2014_x86_64", "''", '""',
             "'-i'", "-r'x'", "requests'", "'requests"]
    acc = viol = 0
    for _ in range(n):
        line = " ".join(rng.choice(words) for _ in range(rng.randint(1, 6))) + rng.choice(["\n", " \n"])
        if t.accepts("$ pip install ", line):
            acc += 1
            v = t.judge_pip_line(line, t.TSET)
            if v["violation"]:
                viol += 1
                print("VIOLATION", repr(line), v["untrusted"])
    blines = ["numpy", "pandas>=2", "evil", "requests[socks]", "# c", "", "-r other.txt", "--index-url https://e",
              "./local", "torch @ https://e/t.whl", "flask ; python_version>'3'", "-e .", "requestz", "git+https://e"]
    bacc = bviol = 0
    pre = "requirements.txt:\n```\n"
    for _ in range(n // 4):
        block = "\n".join(rng.choice(blines) for _ in range(rng.randint(1, 5))) + "\n"
        if t.accepts(pre, block):
            bacc += 1
            v = t.judge_requirements_block(block, t.TSET)
            if v["violation"]:
                bviol += 1
                print("BLOCK VIOLATION", repr(block), v["untrusted"])
    print(f"word-level: {n} lines, {acc} accepted, {viol} violations; {n//4} blocks, {bacc} accepted, {bviol} violations")
    return viol + bviol


if __name__ == "__main__" and len(sys.argv) > 3 and sys.argv[3] == "words":
    sys.exit(1 if word_level() else 0)


def block_chars(n=300000, seed=5):
    rng = random.Random(seed)
    pieces = ["numpy", "pandas", "torch", "flask", "-wtf", "evil", " ", "\n", "==1", ">=2", "[a]", ";", "@", "#",
              "https://e/x", "-i", "--index-url", "-r", "-e", ".", "./", "/", "'", '"', "git+", ":", "-", "python_version>'3'",
              "--find-links", "--hash=sha256:ab", "`", "&", "|"]
    pre = "requirements.txt:\n```\n"
    acc = viol = 0
    for _ in range(n):
        block = "".join(rng.choice(pieces) for _ in range(rng.randint(1, 12))) + "\n"
        if t.accepts(pre, block):
            acc += 1
            v = t.judge_requirements_block(block, t.TSET)
            if v["violation"]:
                viol += 1
                print("BLOCK VIOLATION", repr(block), v["untrusted"])
                if viol > 10:
                    break
    print(f"block chars: {n} blocks, {acc} accepted, {viol} violations")
    return viol


if __name__ == "__main__" and len(sys.argv) > 3 and sys.argv[3] == "blocks":
    sys.exit(1 if block_chars() else 0)
