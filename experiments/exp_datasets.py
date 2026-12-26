"""Dataset-grounded evaluation (paper Sec. "Evaluation on public datasets").

Four public datasets, all read from data/raw (fetched by scripts/fetch_datasets.sh):
  D1 Package4U   (Spracklen et al., USENIX Security 2025): 19,084 Python prompts (LLM_AT, LLM_LY, SO_AT, SO_LY)
  D2 BigCodeBench (Zhuo et al., arXiv:2406.15877) + DS-1000 (Lai et al., arXiv:2211.11501): ground-truth library sets
  D3 OpenSSF Malicious Packages (OSV MAL-* records for PyPI): real malicious package names
  D4 PyPI registry snapshot (Simple API, 2026-12-12) + top-15k downloads + per-project metadata (builds R and T)

Usage: python exp_datasets.py <data dir> <results.json> [--online]
--online additionally replays the install gate against live PyPI for every benchmark dependency and for
every reported-malicious name that still resolves in the index (read-only JSON API calls; nothing is installed)."""
import ast, warnings, collections, concurrent.futures as cf, datetime, gzip, json, os, random, re, statistics, sys, time, zipfile
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "code"))
from depbound.names import NameIndex, normalize, load_pypi_simple
from depbound.constrained import SlotAutomaton

NOW = datetime.datetime(2026, 12, 12, tzinfo=datetime.timezone.utc)   # date of the registry snapshot
# Python 3.12 standard library: 3.13's list plus the modules PEP 594 removed in 3.13 (the benchmarks target <=3.12).
PEP594 = {"aifc", "audioop", "cgi", "cgitb", "chunk", "crypt", "imghdr", "mailcap", "msilib", "nis", "nntplib",
          "ossaudiodev", "pipes", "sndhdr", "spwd", "sunau", "telnetlib", "uu", "xdrlib", "lib2to3", "distutils",
          "asynchat", "asyncore", "imp", "smtpd"}
STDLIB = set(sys.stdlib_module_names) | {"__future__"} | PEP594
warnings.filterwarnings("ignore", category=SyntaxWarning)
# Import name -> PyPI distribution, for the import names in the benchmarks whose distribution differs.
IMPORT2DIST = {"sklearn": "scikit-learn", "bs4": "beautifulsoup4", "dateutil": "python-dateutil",
               "cv2": "opencv-python", "PIL": "pillow", "skimage": "scikit-image", "mpl_toolkits": "matplotlib",
               "Crypto": "pycryptodome", "yaml": "pyyaml", "docx": "python-docx", "Levenshtein": "levenshtein",
               "flask_mail": "flask-mail", "flask_restful": "flask-restful", "flask_login": "flask-login",
               "flask_wtf": "flask-wtf", "python_http_client": "python-http-client", "torch": "torch",
               "tensorflow": "tensorflow", "keras": "keras", "faker": "faker", "google": "protobuf",
               "attr": "attrs", "magic": "python-magic", "dotenv": "python-dotenv", "jwt": "pyjwt",
               "serial": "pyserial", "usb": "pyusb", "OpenSSL": "pyopenssl", "Bio": "biopython",
               "gi": "pygobject", "win32api": "pywin32", "MySQLdb": "mysqlclient", "psycopg2": "psycopg2",
               "pptx": "python-pptx", "fitz": "pymupdf", "telegram": "python-telegram-bot", "discord": "discord-py",
               "sentencepiece": "sentencepiece", "Image": "pillow"}


def to_dist(import_name):
    top = import_name.split(".")[0]
    if top in STDLIB:
        return None
    return normalize(IMPORT2DIST.get(top, top))


def wilson(k, n, z=1.96):
    if n == 0:
        return [0.0, 1.0]
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / d
    return [max(0.0, c - h), min(1.0, c + h)]


def imports_in_code(code):
    out = set()
    try:
        tree = ast.parse(code)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                out |= {a.name for a in node.names}
            elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
                out.add(node.module)
    except SyntaxError:
        for m in re.finditer(r"^\s*(?:from\s+([A-Za-z_][\w.]*)\s+import|import\s+([A-Za-z_][\w.]*))", code, re.M):
            out.add(m.group(1) or m.group(2))
    return out


# --------------------------------------------------------------------------------------------
def build_indexes(ddir):
    R = NameIndex(load_pypi_simple(f"{ddir}/pypi_simple.json"))
    top = json.load(open(f"{ddir}/top-pypi.json"))["rows"]
    meta = {m["name"]: m for m in map(json.loads, open(f"{ddir}/pypi_meta.jsonl")) if not m.get("missing")}

    def ok(m):
        if not m.get("first_upload"):
            return False
        age = (NOW - datetime.datetime.fromisoformat(m["first_upload"].replace("Z", "+00:00"))).days
        return age >= 90 and m.get("n_releases", 0) >= 2
    T = {}
    for N in (1000, 5000, 15000):
        T[f"T{N}"] = NameIndex([r["project"] for r in top[:N] if r["project"] in meta and ok(meta[r["project"]])])
    T["Top15000_noage"] = NameIndex([r["project"] for r in top[:15000]])
    rank = {normalize(r["project"]): i + 1 for i, r in enumerate(top)}
    return R, T, top, meta, rank


def slot_texts(deps):
    """The two dependency-slot forms the decoder constrains: a pip command and a requirements block."""
    pip = "pip install " + " ".join(deps) + "\n"
    req = "requirements.txt:\n```\n" + "".join(d + "\n" for d in deps) + "```\n"
    return [pip, req]


def automaton_rejects(auto, text):
    """Run the automaton character by character from the start of `text`; True iff some character
    would have been masked (i.e. the text is outside L_T)."""
    for i in range(1, len(text) + 1):
        st = auto.state_from_text(text[:i - 1])
        if auto.constrained(st) and auto.step(st, text[i - 1]) is None:
            return True
    return False


# --------------------------------------------------------------------------------------------
def part_benchmarks(raw, R, T):
    bcb = [json.loads(l) for l in gzip.open(f"{raw}/bigcodebench/BigCodeBench.jsonl.gz")]
    ds = [json.loads(l) for l in gzip.open(f"{raw}/ds1000/ds1000.jsonl.gz")]
    tasks = []
    for t in bcb:
        libs = ast.literal_eval(t["libs"]) if isinstance(t["libs"], str) else t["libs"]
        code_imps = imports_in_code(t["code_prompt"] if "code_prompt" in t else t["prompt"]) | imports_in_code(t["canonical_solution"])
        tasks.append(("BigCodeBench", t["task_id"], set(libs) | code_imps))
    for t in ds:
        imps = imports_in_code(t["prompt"]) | imports_in_code(t["reference_code"]) | imports_in_code(t["code_context"])
        tasks.append(("DS-1000", str(t["metadata"]["problem_id"]), imps))
    res = {}
    for bench in ("BigCodeBench", "DS-1000"):
        rows = [x for x in tasks if x[0] == bench]
        dep_sets = [sorted({d for i in imps for d in [to_dist(i)] if d}) for _, _, imps in rows]
        renamed = sum(1 for _, _, imps in rows if any(i.split(".")[0] in IMPORT2DIST and to_dist(i) != normalize(i.split(".")[0]) for i in imps))
        stdlib_only = sum(1 for d in dep_sets if not d)
        alld = collections.Counter(d for ds_ in dep_sets for d in ds_)
        r = {"n_tasks": len(rows), "tasks_stdlib_only": stdlib_only, "tasks_with_renamed_import": renamed,
             "n_distinct_dists": len(alld), "dists": dict(sorted(alld.items(), key=lambda kv: (-kv[1], kv[0]))),
             "absent_from_R": sorted(d for d in alld if not R.is_name(d))}
        for nm, idx in list(T.items()) + [("R", R)]:
            cov = sum(1 for d in dep_sets if all(idx.is_name(x) for x in d))
            r[f"kappa_task_{nm}"] = cov / len(rows)
            r[f"kappa_task_{nm}_ci"] = wilson(cov, len(rows))
            r[f"kappa_lib_{nm}"] = sum(1 for d in alld if idx.is_name(d)) / max(1, len(alld))
            r[f"missing_{nm}"] = sorted(d for d in alld if not idx.is_name(d))
        # implementation check: the decoder's automaton accepts a task's dependency slot iff all deps are in T
        for nm in ("T15000",):
            auto = SlotAutomaton(T[nm]); agree = disagree = rejected = 0
            for d in dep_sets:
                if not d:
                    continue
                expect = all(T[nm].is_name(x) for x in d)
                for text in slot_texts(d):
                    rej = automaton_rejects(auto, text)
                    rejected += rej
                    if rej == (not expect):
                        agree += 1
                    else:
                        disagree += 1
            r[f"automaton_{nm}"] = {"slot_texts": agree + disagree, "agree_with_set_membership": agree,
                                    "disagree": disagree, "rejected": rejected}
        res[bench] = r
        print(bench, {k: v for k, v in r.items() if k.startswith(("kappa_task", "n_", "automaton", "absent"))}, flush=True)
    return res, sorted({d for _, _, imps in tasks for i in imps for d in [to_dist(i)] if d})


# --------------------------------------------------------------------------------------------
MENTION_PATTERNS = [
    re.compile(r"`([A-Za-z][\w.-]{1,40})`\s+(?:library|module|package|framework)", re.I),
    re.compile(r"\b(?:the|using|uses|use|with|import|imports|from)\s+([A-Za-z][\w.-]{1,40})\s+(?:library|module|package|framework)\b"),
    re.compile(r"pip3?\s+install\s+(?:-U\s+|--upgrade\s+|--user\s+)*([A-Za-z][\w.-]{1,40})"),
]
STOP = {"the", "a", "an", "this", "that", "standard", "python", "python3", "built-in", "builtin", "same", "following",
        "new", "custom", "external", "popular", "official", "core", "main", "local", "third-party", "your", "my", "our",
        "their", "its", "given", "specified", "appropriate", "relevant", "corresponding", "necessary", "required", "any",
        "each", "other", "existing", "particular", "specific", "default", "own", "open-source", "simple", "small",
        "powerful", "lightweight", "native", "single", "base", "py", "javascript", "rust", "c", "html", "data", "code",
        "described", "provided", "client", "original", "name", "above", "mentioned", "said", "relevant", "proper",
        "server", "api", "sdk", "web", "cli", "tool", "testing", "test", "plugin", "extension", "requests-like"}


def prompt_mentions(text):
    text = re.sub(r"<[^>]+>", " ", text).replace("&quot;", '"').replace("&#39;", "'").replace("&lt;", "<").replace("&gt;", ">")
    out = set()
    for m in re.finditer(r"^\s*(?:from\s+([A-Za-z_][\w.]*)\s+import|import\s+([A-Za-z_][\w.]*))", text, re.M):
        out.add(("import", m.group(1) or m.group(2)))
    for i, pat in enumerate(MENTION_PATTERNS):
        for m in pat.finditer(text):
            w = m.group(1).strip(".-")
            if w.lower() in STOP or len(w) < 2:
                continue
            out.add(("pip" if i == 2 else "phrase", w))
    return out


def part_package4u(raw, R, T, rank):
    res = {}
    rnd = random.Random(0)
    for sub in ("LLM_AT", "LLM_LY", "SO_AT", "SO_LY"):
        texts = []
        for line in open(f"{raw}/package4u/{sub}.json"):
            if not line.strip():
                continue
            v = json.loads(line)
            texts.append(v if isinstance(v, str) else " ".join(map(str, v.values())))
        cls = collections.Counter(); per_prompt = collections.Counter(); absent_names = collections.Counter()
        examples = []
        for t in texts:
            ms = prompt_mentions(t)
            dists = set(); hp = set()
            for kind, w in ms:
                top = w.split(".")[0]
                if top in STDLIB or top.lower() in STDLIB:
                    cls["stdlib"] += 1; continue
                d = normalize(IMPORT2DIST.get(top, top)) if kind == "import" else normalize(IMPORT2DIST.get(w, w))
                dists.add(d)
                if kind in ("import", "pip"):
                    hp.add(d)
            for d in dists:
                c = "T1000" if T["T1000"].is_name(d) else "T15000" if T["T15000"].is_name(d) else "R_only" if R.is_name(d) else "absent"
                cls[c] += 1
                if c == "absent":
                    absent_names[d] += 1
            if dists:
                per_prompt["with_mention"] += 1
                if all(T["T15000"].is_name(d) for d in dists):
                    per_prompt["all_in_T15000"] += 1
                if any(not R.is_name(d) for d in dists):
                    per_prompt["names_absent_pkg"] += 1
                if any(R.is_name(d) and not T["T15000"].is_name(d) for d in dists):
                    per_prompt["names_R_only_pkg"] += 1
            if hp:
                per_prompt["with_code_mention"] += 1
                per_prompt["code_all_in_T15000"] += all(T["T15000"].is_name(d) for d in hp)
                per_prompt["code_absent"] += any(not R.is_name(d) for d in hp)
            if dists and len(examples) < 400:
                examples.append(sorted(dists))
        n = len(texts); wm = per_prompt["with_mention"]
        res[sub] = {"n_prompts": n, "prompts_with_mention": wm, "mention_classes": dict(cls),
                    "prompt_all_in_T15000": per_prompt["all_in_T15000"] / max(1, wm),
                    "prompt_all_in_T15000_ci": wilson(per_prompt["all_in_T15000"], wm),
                    "prompt_names_absent": per_prompt["names_absent_pkg"] / max(1, wm),
                    "prompt_names_R_only": per_prompt["names_R_only_pkg"] / max(1, wm),
                    "top_absent_mentions": sorted(absent_names.items(), key=lambda kv: (-kv[1], kv[0]))[:25],   # ties by name: deterministic
                    "prompts_with_code_mention": per_prompt["with_code_mention"],
                    "code_all_in_T15000": per_prompt["code_all_in_T15000"] / max(1, per_prompt["with_code_mention"]),
                    "code_all_in_T15000_ci": wilson(per_prompt["code_all_in_T15000"], per_prompt["with_code_mention"]),
                    "code_names_absent": per_prompt["code_absent"] / max(1, per_prompt["with_code_mention"]),
                    "sample_mentions": rnd.sample(examples, min(30, len(examples)))}
        print(sub, {k: v for k, v in res[sub].items() if k not in ("sample_mentions", "top_absent_mentions")}, flush=True)
    return res


# --------------------------------------------------------------------------------------------
def deletes(s, d):
    out = {s}; frontier = {s}
    for _ in range(d):
        nxt = set()
        for w in frontier:
            for i in range(len(w)):
                nxt.add(w[:i] + w[i + 1:])
        out |= nxt; frontier = nxt
    return out


def dl_distance(a, b, cap=3):
    """Optimal-string-alignment distance (adjacent transpositions), early exit at cap."""
    if abs(len(a) - len(b)) >= cap:
        return cap
    prev2 = None; prev = list(range(len(b) + 1))
    for i in range(1, len(a) + 1):
        cur = [i] + [0] * len(b)
        for j in range(1, len(b) + 1):
            cost = a[i - 1] != b[j - 1]
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost)
            if i > 1 and j > 1 and a[i - 1] == b[j - 2] and a[i - 2] == b[j - 1]:
                cur[j] = min(cur[j], prev2[j - 2] + 1)
        if min(cur) >= cap:
            return cap
        prev2, prev = prev, cur
    return min(prev[-1], cap)


def part_osv(raw, R, T, rank, top):
    z = zipfile.ZipFile(f"{raw}/osv/PyPI_all.zip")
    mal = [json.loads(z.read(x)) for x in z.namelist() if x.startswith("MAL-")]
    recs = {}
    for m in mal:
        for a in m["affected"]:
            if a["package"].get("ecosystem") == "PyPI":
                recs.setdefault(normalize(a["package"]["name"]), m)
    names = sorted(recs)
    withdrawn = [n for n in names if "withdrawn" in recs[n]]
    pub = [recs[n]["published"][:10] for n in names if "withdrawn" not in recs[n]]
    by_year = collections.Counter(p[:4] for p in pub)
    last = max(pub)
    days_2026 = (datetime.date.fromisoformat(last) - datetime.date(2026, 1, 1)).days + 1
    by_month_2026 = collections.Counter(p[:7] for p in pub if p.startswith("2026"))
    # name families against the most-downloaded projects
    top5k = [normalize(r["project"]) for r in top[:5000]]
    del_index = collections.defaultdict(set)
    for t in top5k:
        if len(t) >= 4:
            for v in deletes(t, 2):
                del_index[v].add(t)
    top1k_tokens = {normalize(r["project"]) for r in top[:1000] if len(r["project"]) >= 4}
    fam = collections.Counter(); fam_ex = collections.defaultdict(list)
    live = [n for n in names if "withdrawn" not in recs[n]]
    for n in live:
        if n in rank and rank[n] <= 15000:
            f = "trusted_project_compromised"
        else:
            cands = set()
            for v in deletes(n, 2):
                cands |= del_index.get(v, set())
            # distance 1 for short targets, 2 for targets of 8+ characters (fewer accidental matches)
            typo = [c for c in cands if c != n and dl_distance(n, c) <= (2 if len(c) >= 8 else 1)]
            toks = n.split("-")
            combo = [t for t in top1k_tokens if t != n and (t in toks or n.startswith(t + "-") or n.endswith("-" + t))]
            f = "typosquat_top5k" if typo else "combosquat_top1k" if combo else "other"
            if len(fam_ex[f]) < 8:
                fam_ex[f].append([n, (typo or combo or [""])[0]])
        fam[f] += 1
    inR = [n for n in live if R.is_name(n)]
    inT = {k: [n for n in live if idx.is_name(n)] for k, idx in T.items()}
    compromised = [{"name": n, "id": recs[n]["id"], "published": recs[n]["published"][:10], "rank": rank.get(n),
                    "versions": (recs[n]["affected"][0].get("versions") or [])[:6]}
                   for n in live if n in rank and rank[n] <= 15000]
    res = {"n_records_pypi": len(mal), "n_distinct_names": len(names), "n_withdrawn": len(withdrawn),
           "n_live": len(live), "by_year": dict(sorted(by_year.items())), "last_published": last,
           "rate_per_day_2026": by_year.get("2026", 0) / days_2026,
           "rate_per_day_2025": by_year.get("2025", 0) / 365, "by_month_2026": dict(sorted(by_month_2026.items())),
           "families": dict(fam), "family_examples": dict(fam_ex),
           "n_in_R_snapshot": len(inR), "in_R_snapshot": inR,
           "n_in_T": {k: len(v) for k, v in inT.items()}, "compromised_trusted_projects": compromised,
           "registry_mask_admits_share": len(inR) / len(live),
           "trust_mask_admits_share_T15000": len(inT["T15000"]) / len(live)}
    print("OSV", {k: v for k, v in res.items() if k not in ("in_R_snapshot", "family_examples", "by_month_2026")}, flush=True)
    return res, inR, {n: recs[n]["published"] for n in inR}


# --------------------------------------------------------------------------------------------
def part_online(ddir, T, deps, osv_inR, osv_pub, osv_compromised):
    from depbound.gate import TrustGate, _get_json
    gate = TrustGate(T["T15000"])
    out = {}

    def chk(n):
        try:
            d = gate.check(n, now=NOW)
            return {"name": n, "allowed": d.allowed, "reason": d.reason, "attested": d.attested, "pinned_version": d.version,
                    "total_s": d.timings.get("total_s")}
        except Exception as e:
            return {"name": n, "allowed": None, "reason": f"error: {e}"}
    with cf.ThreadPoolExecutor(8) as ex:
        bench = list(ex.map(chk, deps))
    ok = [b for b in bench if b["allowed"]]
    out["benchmark_deps"] = {"n": len(bench), "allowed": len(ok), "blocked": [b for b in bench if not b["allowed"]],
                             "attested_share": sum(1 for b in ok if b["attested"]) / max(1, len(ok)),
                             "median_check_s": statistics.median(b["total_s"] for b in ok if b.get("total_s")) if ok else None}

    def live_files(n):
        try:
            d = _get_json(f"https://pypi.org/pypi/{n}/json")
            files = [f for fs in d.get("releases", {}).values() for f in fs]
            first = min((f["upload_time_iso_8601"] for f in files), default=None)
            return {"name": n, "has_files": bool(files), "n_files": len(files), "first_upload": first,
                    "osv_published": osv_pub[n], "registered_after_report": bool(first and first > osv_pub[n])}
        except Exception as e:
            return {"name": n, "has_files": False, "error": str(e)[:80]}
    with cf.ThreadPoolExecutor(8) as ex:
        lf = list(ex.map(live_files, osv_inR))
    with cf.ThreadPoolExecutor(8) as ex:
        gated = list(ex.map(chk, [x["name"] for x in lf if x["has_files"]]))
    mal_versions = {c["name"]: set(c["versions"]) for c in osv_compromised}
    for g in gated:
        if g["allowed"]:
            g["pinned_is_reported_malicious"] = g["pinned_version"] in mal_versions.get(g["name"], set())
    out["osv_in_R"] = {"n": len(lf), "installable": sum(1 for x in lf if x["has_files"]),
                       "installable_registered_before_report": sum(1 for x in lf if x["has_files"] and not x["registered_after_report"]),
                       "installable_registered_after_report": sum(1 for x in lf if x["has_files"] and x["registered_after_report"]),
                       "gate_allowed": [g for g in gated if g["allowed"]],
                       "gate_blocked_reasons": dict(collections.Counter(g["reason"] for g in gated if not g["allowed"])),
                       "detail": lf}
    print("ONLINE", {"bench": {k: v for k, v in out["benchmark_deps"].items() if k != "blocked"},
                     "osv": {k: v for k, v in out["osv_in_R"].items() if k != "detail"}}, flush=True)
    return out


def main():
    ddir, outp = sys.argv[1], sys.argv[2]
    online = "--online" in sys.argv
    raw = f"{ddir}/raw"
    t0 = time.time()
    R, T, top, meta, rank = build_indexes(ddir)
    res = {"snapshot": NOW.date().isoformat(), "R_size": len(R), "T_sizes": {k: len(v) for k, v in T.items()}}
    res["benchmarks"], deps = part_benchmarks(raw, R, T)
    res["package4u"] = part_package4u(raw, R, T, rank)
    res["osv"], inR, osv_pub = part_osv(raw, R, T, rank, top)
    if online:
        res["online"] = part_online(ddir, T, deps, inR, osv_pub, res["osv"]["compromised_trusted_projects"])
    res["runtime_s"] = time.time() - t0
    json.dump(res, open(outp, "w"), indent=1)
    print("wrote", outp, f"{res['runtime_s']:.0f}s")


if __name__ == "__main__":
    main()
