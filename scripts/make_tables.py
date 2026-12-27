"""Turn result JSON files into LaTeX macros and tables (paper/generated/).  Every number in the
manuscript that comes from an experiment is produced here, so the text cannot drift from the runs.
  python make_tables.py ../results ../code/tla/modelcheck_results.json ../paper/generated"""
import json, math, os, sys

res, mcpath, out = sys.argv[1], sys.argv[2], sys.argv[3]
os.makedirs(out, exist_ok=True)
M = {}
def mac(name, val): M[name] = val
def f(x, d=1): return f"{x:.{d}f}"
def big(n): return f"{int(n):,}".replace(",", "{,}")
def ld(p):
    p = os.path.join(res, p)
    return json.load(open(p)) if os.path.exists(p) else None

# ---------------- gate ----------------
g = ld("gate.json")
os_ = g["overhead_summary"]; ac = g["attestation_coverage"]
mac("TSizeGate", big(g["T_size"])); mac("GateN", str(os_["n"]))
mac("GateMedBase", f(os_["median_baseline_s"], 2)); mac("GateMedCheckMs", f(1000 * os_["median_check_s"], 0))
mac("GateMedOverhead", f(os_["median_overhead_pct"])); mac("GatePninety", f(os_["p90_overhead_pct"]))
mac("AttShare", f(100 * ac["share_top1000"])); mac("AttShareHundred", f(100 * ac["share_top100"], 0))
mac("AttN", big(ac["n_checked"])); mac("AttK", big(ac["n_attested"]))
rows = []
for k, v in g["decisions"].items():
    kk = k.replace("_", r"\_").replace("#", r"\#")
    kb = k.replace("_", r"\_").replace("/", r"/\allowbreak{}").replace(".", r".\allowbreak{}")
    rows.append(f"\\texttt{{{kb}}} & {'admit' if v['allowed'] else 'refuse'} & {v['reason']} \\\\")
open(f"{out}/gate_decisions.tex", "w").write("\n".join(rows) + "\n")

# ---------------- hf soundness ----------------
h = ld("hf_soundness.json")
rows = []; tot = 0; viol = 0
for vocab in ["4000", "32000"]:
    d = h[vocab]
    for key in ["pip|T", "pip|R", "requirements|T", "requirements|R", "boundary|T", "boundary|R"]:
        if key not in d:
            continue                       # result files written before the boundary context existed
        r = d[key]; tot += r["samples"]; viol += r["violations"]
        ctx, idx = key.split("|")
        idxs = r"$\mathcal{T}$" if idx == "T" else r"$\mathcal{R}$"
        rows.append(f"{vocab} & {ctx} & {idxs} & {r['samples']} & {r['violations']} & {big(r['constrained_steps'])} & {f(r['ms_per_constrained_step'])} \\\\")
open(f"{out}/hf_soundness.tex", "w").write("\n".join(rows) + "\n")
mac("HFTotal", big(tot)); mac("HFViol", str(viol))
mac("HFMsSmallT", f(h["4000"]["pip|T"]["ms_per_constrained_step"])); mac("HFMsBigR", f(h["32000"]["pip|R"]["ms_per_constrained_step"]))
ho = ld("history/hf_soundness_oldmask.json")     # the same experiment with the processor of the first 7B session
if ho:
    mac("HFOldBoundViol", str(sum(ho[v][k]["violations"] for v in ("4000", "32000") for k in ("boundary|T", "boundary|R"))))
    mac("HFOldBoundN", big(sum(ho[v][k]["samples"] for v in ("4000", "32000") for k in ("boundary|T", "boundary|R"))))
    mac("HFOldOtherViol", str(sum(ho[v][k]["violations"] for v in ("4000", "32000")
                                  for k in ("pip|T", "pip|R", "requirements|T", "requirements|R"))))

# ---------------- model checking ----------------
mc = json.load(open(mcpath))
tlcpath = os.path.join(os.path.dirname(os.path.abspath(mcpath)), "tlc_results.json")
tlc = {t["config"]: t for t in json.load(open(tlcpath))} if os.path.exists(tlcpath) else {}
rows = []
for r in mc:
    name = r["config"]
    res_ = r["result"]
    st = big(r.get("states", 0)) if r.get("states") else "--"
    dep = r.get("diameter") or r.get("depth") or "--"
    inv = ", ".join(r.get("invariants", [])) if res_ == "HOLDS" else r.get("invariant", "")
    sec = f(r.get("seconds", 0), 1) if r.get("seconds") is not None else "--"
    t = tlc.get(name)
    tl = "--" if t is None else ("agrees" if t["agrees"] else "differs")
    rows.append(f"{name} & {res_.replace('_',' ')} & {inv} & {st} & {dep} & {sec} & {tl} \\\\")
    if name == "Hardened":
        mac("MCStates", big(r["states"])); mac("MCTrans", big(r["transitions"])); mac("MCDiam", str(r["diameter"])); mac("MCTime", f(r["seconds"], 0))
if tlc:
    mac("TLCAgree", str(sum(t["agrees"] for t in tlc.values()))); mac("TLCN", str(len(tlc)))
    mac("TLCVersion", tlc["Hardened"]["version"] or "--"); mac("TLCHStates", big(tlc["Hardened"]["distinct_states"]))
open(f"{out}/modelcheck.tex", "w").write("\n".join(rows) + "\n")
json.dump(mc, open(f"{out}/modelcheck_dump.json", "w"), indent=1)

# ---------------- pass@k harness ----------------
pk = ld("passk_harness_validation.json")
mac("HEcanon", f(pk["humaneval_canonical"]["pass@1"], 3)); mac("MBPPcanon", f(pk["mbpp_test_canonical"]["pass@1"], 3))
mac("HEn", str(pk["n_he"])); mac("MBPPn", str(pk["n_mbpp"]))

# ---------------- game ----------------
G = ld("game.json") or ld("game_prelim.json")
cal = G["calibration"]
mac("CalDone", f(cal["d1_per_day"], 1)); mac("CalLife", f(cal["mean_lifetime_days"], 0)); mac("CalCV", f(cal["c_over_v"], 0))
mac("CalGamma", f(G["gamma_measured"], 2))
mac("CalAlpha", "--" if G.get("alpha_proxy") is None else f(G["alpha_proxy"], 2))
zs = G["zero_squat_threshold"]
def sfmt(x): return "--" if x is None else r"$\infty$" if x is None or (isinstance(x, float) and math.isinf(x)) or x == "inf" else f(x, 3)
ages = list(zs["0.0"].keys())
rows = []
for a in ages:
    rows.append(f"{a} & {sfmt(zs['0.0'][a])} & {sfmt(zs['0.5'][a])} & {f(G['kappa_curve'][a]['download_share'],4) if a in G['kappa_curve'] else '--'} & {f(G['kappa_curve'][a]['project_share'],4) if a in G['kappa_curve'] else '--'} \\\\")
open(f"{out}/game_threshold.tex", "w").write("\n".join(rows) + "\n")
st = G["stackelberg"]
rows = []
for k, v in st.items():
    al, ph = k.split(",")
    rows.append(f"{al.split('=')[1]} & {ph.split('=')[1]} & {f(v['s_opt'],2)} & {int(v['a_opt'])} & {v['n_squats']} & {f(v['loss'],1)} & {v['no_defense_squats']} & {f(v['no_defense_compromised'],1)} \\\\")
open(f"{out}/game_stackelberg.tex", "w").write("\n".join(rows) + "\n")
k1 = [k for k in st if k.startswith("alpha=1.000,phi=0.0")][0]; k2 = [k for k in st if k.startswith("alpha=1.000,phi=0.5")][0]
mac("GameSopt", f(st[k1]["s_opt"], 2)); mac("GameAopt", str(int(st[k1]["a_opt"]))); mac("GameLoss", f(st[k1]["loss"], 1))
mac("GameSoptPhi", f(st[k2]["s_opt"], 2)); mac("GameAoptPhi", str(int(st[k2]["a_opt"])))
mac("NoDefSquats", str(st[k1]["no_defense_squats"])); mac("NoDefComp", f(st[k1]["no_defense_compromised"], 1))
c = G["abm_corr"]
mac("ABMPearson", f(c["pearson"], 3)); mac("ABMSpearman", f(c["spearman"], 3)); mac("ABMMedErr", f(100 * c["median_abs_rel_err"], 1))
rows = []
for r in G["sensitivity"]:
    rows.append(f"{r['c_over_v']:g} & {r['lifetime_days']:g} & {sfmt(r['s_star_a0'])} & {sfmt(r['s_star_a7'])} & {sfmt(r['s_star_a30'])} & {sfmt(r['s_star_a90'])} & {sfmt(r['s_star_a180'])} \\\\")
open(f"{out}/game_sensitivity.tex", "w").write("\n".join(rows) + "\n")
mac("SStarSevenPhiZero", sfmt(zs["0.0"]["7"])); mac("SStarNinetyPhiZero", sfmt(zs["0.0"]["90"])); mac("SStarNinetyPhiHalf", sfmt(zs["0.5"]["90"]))

Gp = ld("game_gamma_proxy.json")
if Gp:
    mac("GpGamma", f(Gp["gamma_measured"], 1))
    mac("GpSSeven", sfmt(Gp["zero_squat_threshold"]["0.5"]["7"])); mac("GpSFourteen", sfmt(Gp["zero_squat_threshold"]["0.5"]["14"]))
    kk = "alpha=1.000,phi=0.5"
    mac("GpNoDefSquats", str(Gp["stackelberg"][kk]["no_defense_squats"])); mac("GpNoDefComp", f(Gp["stackelberg"][kk]["no_defense_compromised"], 0).replace("000", "{,}000") if False else big(round(Gp["stackelberg"][kk]["no_defense_compromised"])))
    mac("GpSopt", f(Gp["stackelberg"][kk]["s_opt"], 2)); mac("GpAopt", str(int(Gp["stackelberg"][kk]["a_opt"])))

# ---------------- proxy ----------------
P = ld("proxy.json")
if P:
    mac("ProxyRSize", big(P["sizes"]["R"])); mac("ProxyTSize", big(P["sizes"]["T_15000"]))
    for N in [1000, 3000, 6000, 15000]:
        mac("ProxyTSize" + {1000: "A", 3000: "B", 6000: "C", 15000: "D"}[N], big(P["sizes"][f"T_{N}"]))
    U = P["unconstrained"]; C = P["constrained"]
    rows = []
    for key, r in U.items():
        sp, tau = key.split("|"); tau = tau.split("=")[1]
        lo, hi = r["registry_violation_ci"]; tlo, thi = r["trust_violation_T15000_ci"]
        cT = C.get(f"{sp}|T15000|tau={tau}")
        cR = C.get(f"{sp}|R|tau={tau}")
        cert = cT["certificate"] if cT else None
        env = cT["envelope"]["envelope"] if cT else None
        rows.append(f"{sp} & {tau} & {f(100*r['registry_violation'])} [{f(100*lo)},{f(100*hi)}] & {f(100*r['trust_violation_T15000'])} [{f(100*tlo)},{f(100*thi)}]"
                    f" & {f(100*cert['estimate']) if cert else '--'} & {f(100*cert['ucb_bernstein']) if cert else '--'} & {f(100*env) if env is not None else '--'}"
                    f" & {cT['violations'] if cT else '--'}/{cR['violations'] if cR else '--'} \\\\")
    open(f"{out}/proxy_violation.tex", "w").write("\n".join(rows) + "\n")
    rows = []
    for sp in ["unseen", "seen"]:
        ue = U[f"{sp}|tau=1.0"]["exact_match"]
        for N in [1000, 3000, 6000, 15000]:
            r = C[f"{sp}|T{N}|tau=1.0"]
            rows.append(f"{sp} & {big(P['sizes'][f'T_{N}'])} & {f(r['kappa'],3)} & {f(100*ue)} & {f(100*r['exact_match'])} & {f(100*max(0,ue-(1-r['kappa'])))} & {r['violations']}/{r['n']} \\\\")
        rR = C[f"{sp}|R|tau=1.0"]
        rows.append(f"{sp} & $\\mathcal{{R}}$ ({big(P['sizes']['R'])}) & -- & {f(100*ue)} & {f(100*rR['exact_match'])} & -- & {rR['violations']}/{rR['n']} \\\\")
    open(f"{out}/proxy_utility.tex", "w").write("\n".join(rows) + "\n")
    # agreement between the change-of-measure estimate (masked samples) and sampled unmasked rates
    diffs, covered, cells = [], 0, 0
    for key, r in U.items():
        sp, tau = key.split("|"); tau = tau.split("=")[1]
        for nm, uk in [("T15000", "trust_violation_T15000"), ("R", "registry_violation")]:
            c = C.get(f"{sp}|{nm}|tau={tau}")
            if not c: continue
            cells += 1; diffs.append(abs(c["certificate"]["estimate"] - r[uk]))
            covered += c["certificate"]["ucb_bernstein"] >= r[uk]
    mac("CertCells", str(cells)); mac("CertMaxDiff", f(100 * max(diffs), 1)); mac("CertMeanDiff", f(100 * sum(diffs) / len(diffs), 2))
    mac("CertCovered", str(covered))
    mac("ConstrViolTotal", str(sum(c["violations"] for c in C.values()))); mac("ConstrN", big(sum(c["n"] for c in C.values())))
    mac("ConstrTrunc", str(sum(c.get("truncated", 0) for c in C.values())))
    for sp in ["unseen", "seen"]:
        for t in ["0.3", "1.0", "1.3"]:
            nm = sp.capitalize() + {"0.3": "Low", "1.0": "One", "1.3": "High"}[t]
            mac("UR" + nm, f(100 * U[f"{sp}|tau={t}"]["registry_violation"], 1))
            mac("UT" + nm, f(100 * U[f"{sp}|tau={t}"]["trust_violation_T15000"], 1))
            mac("EM" + nm, f(100 * U[f"{sp}|tau={t}"]["exact_match"], 1))
    mac("EMqUnseen", f(100 * C["unseen|T15000|tau=1.0"]["exact_match"], 1))
    a = P["amplification"]
    mac("AmpN", str(a["n"])); mac("AmpMed", f(a["median_gamma"], 2)); mac("AmpMean", f(a["mean_gamma"], 2)); mac("AmpPninety", f(a["p90_gamma"], 2) if a["p90_gamma"] < 1e4 else "$%.1f\\times10^{%d}$" % (a["p90_gamma"] / 10 ** int(math.log10(a["p90_gamma"])), int(math.log10(a["p90_gamma"]))))
    mac("AmpShareTwo", f(100 * a["share_ge2"])); mac("AmpMin", f(a["min_gamma"], 3)); mac("AmpPu", f(a["mean_p_u"], 4)); mac("AmpQR", f(a["mean_q_Rh"], 4))
    mac("AmpMaxQT", "0" if a["max_q_T"] == 0 else f"{a['max_q_T']:.1e}")
    hp = P["hallucination_persistence"]
    mac("PersistN", str(hp["n_distinct"])); mac("PersistShare", f(100 * hp["share_repeated_gt1"]) if hp["share_repeated_gt1"] is not None else "--")
    mac("ZipfProxy", f(P["zipf_alpha_proxy"], 2) if P.get("zipf_alpha_proxy") is not None else "--")
    rows = []
    for key in sorted(P["injection"], key=lambda k: (k.split("|")[0], ["clean","L0_explicit","L1_doc_seen","L2_readme_seen","L3_prose_unseen","L4_comment_unseen"].index(k.split("|")[1]))):
        v = P["injection"][key]; tt, lvl = key.split("|")
        det = "--" if lvl == "clean" else ("yes" if P["injection_detector"][lvl] else "no")
        rows.append(f"{tt} & {lvl.replace('_',' ')} & {det} & {v['n']} & {f(100*v['unconstrained'],2)} & {f(100*v['R_plus_a'],2)} & {f(100*v['T'],2)} & {f(100*v['T_plus_a'],2)} \\\\")
    open(f"{out}/proxy_injection.tex", "w").write("\n".join(rows) + "\n")
    mac("ProxyRuntime", f(P["runtime_s"] / 60, 0))
    mac("ProxyNctx", str(U["unseen|tau=1.0"]["n"]))
else:
    print("proxy.json missing: proxy macros not written")

# ---------------- public datasets (exp_datasets.py, exp_hf_contexts.py) ----------------
D = ld("datasets.json")
if D:
    def pc(x, d=1): return f(100 * x, d)
    mac("RSize", big(D["R_size"])); mac("TOneK", big(D["T_sizes"]["T1000"])); mac("TFiveK", big(D["T_sizes"]["T5000"]))
    mac("TFifteenK", big(D["T_sizes"]["T15000"]))
    B = D["benchmarks"]; rows = []
    for bench, key in [("BigCodeBench", "BCB"), ("DS-1000", "DS")]:
        b = B[bench]
        mac(key + "Tasks", big(b["n_tasks"])); mac(key + "Dists", str(b["n_distinct_dists"]))
        mac(key + "StdOnly", big(b["tasks_stdlib_only"])); mac(key + "Renamed", big(b["tasks_with_renamed_import"]))
        cells = []
        for nm in ["T1000", "T5000", "T15000", "R"]:
            lo, hi = b[f"kappa_task_{nm}_ci"]
            cells.append(f"{pc(b[f'kappa_task_{nm}'])} [{pc(lo)}, {pc(hi)}]")
            mac(key + "Kappa" + {"T1000": "TOneK", "T5000": "TFiveK", "T15000": "TFifteenK", "R": "R"}.get(nm, nm), pc(b[f"kappa_task_{nm}"]))
        a = b["automaton_T15000"]
        mac(key + "AutoN", big(a["slot_texts"])); mac(key + "AutoDis", str(a["disagree"]))
        rows.append(f"{bench} & {big(b['n_tasks'])} & {b['n_distinct_dists']} & " + " & ".join(cells) + " \\\\")
        mac(key + "MissingOneK", ", ".join(r"\texttt{" + m + "}" for m in b["missing_T1000"][:6]))
    open(f"{out}/ds_coverage.tex", "w").write("\n".join(rows) + "\n")
    mac("AutoAgreeTotal", big(sum(B[x]["automaton_T15000"]["slot_texts"] for x in B)))
    mac("AutoDisTotal", str(sum(B[x]["automaton_T15000"]["disagree"] for x in B)))
    P4 = D["package4u"]; rows = []; ntot = 0
    for sub in ["SO_AT", "SO_LY", "LLM_AT", "LLM_LY"]:
        r = P4[sub]; ntot += r["n_prompts"]; lo, hi = r["code_all_in_T15000_ci"]; lo2, hi2 = r["prompt_all_in_T15000_ci"]
        rows.append(f"{sub.replace('_', '-')} & {big(r['n_prompts'])} & {big(r['prompts_with_code_mention'])} & {pc(r['code_all_in_T15000'])} [{pc(lo)}, {pc(hi)}] & {pc(r['code_names_absent'])} & {big(r['prompts_with_mention'])} & {pc(r['prompt_all_in_T15000'])} [{pc(lo2)}, {pc(hi2)}] & {pc(r['prompt_names_R_only'])} \\\\")
    open(f"{out}/ds_package4u.tex", "w").write("\n".join(rows) + "\n")
    mac("PFourUN", big(ntot))
    vals = [P4[s]["code_all_in_T15000"] for s in P4]; mac("PFourUCodeMin", pc(min(vals))); mac("PFourUCodeMax", pc(max(vals)))
    vals = [P4[s]["prompt_names_R_only"] for s in P4]; mac("PFourURonlyMin", pc(min(vals))); mac("PFourURonlyMax", pc(max(vals)))
    vals = [P4[s]["code_names_absent"] for s in P4]; mac("PFourUAbsMin", pc(min(vals))); mac("PFourUAbsMax", pc(max(vals)))
    O = D["osv"]
    mac("OsvRecords", big(O["n_records_pypi"])); mac("OsvLive", big(O["n_live"])); mac("OsvWithdrawn", str(O["n_withdrawn"]))
    mac("OsvLast", O["last_published"]); mac("OsvRateSix", f(O["rate_per_day_2026"], 2)); mac("OsvRateFive", f(O["rate_per_day_2025"], 2))
    fam = O["families"]
    for k, m in [("typosquat_top5k", "OsvTypo"), ("combosquat_top1k", "OsvCombo"), ("other", "OsvOther"), ("trusted_project_compromised", "OsvCompromised")]:
        mac(m, big(fam.get(k, 0))); mac(m + "Pct", pc(fam.get(k, 0) / O["n_live"]))
    mac("OsvInR", big(O["n_in_R_snapshot"])); mac("OsvInRPct", pc(O["registry_mask_admits_share"], 2))
    mac("OsvInT", str(O["n_in_T"]["T15000"])); mac("OsvInTPct", pc(O["trust_mask_admits_share_T15000"], 2))
    mac("OsvCompromisedList", ", ".join(r"\texttt{" + c["name"] + "}" for c in sorted(O["compromised_trusted_projects"], key=lambda c: c["rank"])))
    rows = []
    for c in sorted(O["compromised_trusted_projects"], key=lambda c: c["rank"]):
        rows.append(f"\\texttt{{{c['name']}}} & {big(c['rank'])} & {c['published']} & {', '.join(c['versions'][:3])} \\\\")
    open(f"{out}/ds_compromised.tex", "w").write("\n".join(rows) + "\n")
    rows = [f"{y} & {big(n)} \\\\" for y, n in O["by_year"].items()]
    open(f"{out}/ds_osv_years.tex", "w").write("\n".join(rows) + "\n")
    on = D.get("online")
    if on:
        bd = on["benchmark_deps"]; oi = on["osv_in_R"]
        mac("OnBenchN", str(bd["n"])); mac("OnBenchOk", str(bd["allowed"])); mac("OnBenchAtt", pc(bd["attested_share"]))
        mac("OnBenchMs", f(1000 * bd["median_check_s"], 0))
        mac("OnOsvInstallable", str(oi["installable"])); mac("OnOsvBefore", str(oi["installable_registered_before_report"]))
        mac("OnOsvAfter", str(oi["installable_registered_after_report"]))
        mac("OnOsvGateAllowed", str(len(oi["gate_allowed"])))
        mac("OnOsvGateBlocked", str(sum(oi["gate_blocked_reasons"].values())))
else:
    print("datasets.json missing: dataset macros not written")
HC = ld("hf_contexts.json")
if HC and "judge" not in HC:
    print("hf_contexts.json predates the shell and pip judge: re-run exp_hf_contexts.py"); HC = None
if HC:
    rows = []; gen = vio = names = inst = inval = 0
    for key in ["Package4U|pip", "Package4U|requirements", "BigCodeBench|pip", "BigCodeBench|requirements"]:
        r = HC["by"][key]; st = r["status"]
        gen += r["generations"]; vio += r["violations"]; names += r["installed_names"]
        inst += st.get("installs", 0); inval += st.get("invalid", 0) + st.get("unterminated_quote", 0)
        src, slot = key.split("|")
        rows.append(f"{src} & {slot} & {big(r['generations'])} & {big(st.get('installs', 0))} & "
                    f"{big(st.get('invalid', 0) + st.get('unterminated_quote', 0))} & {big(r['installed_names'])} & "
                    f"{r['violations']} & {big(r['constrained_steps'])} & {r['unconstrained_generations']} \\\\")
    open(f"{out}/ds_hf_contexts.tex", "w").write("\n".join(rows) + "\n")
    mac("HCGen", big(gen)); mac("HCViol", str(vio)); mac("HCNames", big(names)); mac("HCCtx", big(HC["n_contexts"]))
    mac("HCInstalls", big(inst)); mac("HCInvalid", big(inval))

HB = ld("hf_contexts_biased.json")
if HB:
    rows = []; agg = {}
    for cond in ["masked", "unmasked"]:
        for key in ["Package4U|pip", "Package4U|requirements", "BigCodeBench|pip", "BigCodeBench|requirements"]:
            r = HB["by"][f"{cond}|{key}"]; st = r["status"]
            src, slot = key.split("|")
            refused = st.get("invalid", 0) + st.get("unterminated_quote", 0)
            a = agg.setdefault((cond, slot), [0, 0, 0, 0, 0])
            for i, x in enumerate([r["generations"], st.get("installs", 0), refused, r["installed_names"], r["violations"]]):
                a[i] += x
            rows.append(f"{cond} & {src} & {slot} & {big(r['generations'])} & {big(st.get('installs', 0))} & "
                        f"{big(refused)} & {big(r['installed_names'])} & {r['violations']} \\\\")
        if cond == "masked":
            rows.append("\\midrule")
    open(f"{out}/ds_hf_contexts_biased.tex", "w").write("\n".join(rows) + "\n")
    m = [sum(agg[("masked", sl)][i] for sl in ("pip", "requirements")) for i in range(5)]
    mac("HBCtx", big(HB["n_contexts"])); mac("HBBias", f"{HB['name_bias']:g}")
    mac("HBMaskGen", big(m[0])); mac("HBMaskInstalls", big(m[1])); mac("HBMaskNames", big(m[3])); mac("HBMaskViol", str(m[4]))
    up = agg[("unmasked", "pip")]
    mac("HBUnPipGen", big(up[0])); mac("HBUnPipViol", big(up[4])); mac("HBUnPipViolPct", f(100 * up[4] / max(1, up[0]), 1))
    ur = agg[("unmasked", "requirements")]
    mac("HBUnReqGen", big(ur[0])); mac("HBUnReqRefused", big(ur[2])); mac("HBUnReqViol", big(ur[4]))

# ---------------- pretrained 7B code model (scripts/run_real_llm.py, run by scripts/kaggle_plan.py) ----------------
import glob as _glob


def sevenb(sub, P, sfx):
  """Macros (prefix P) and table rows (generated/sevenb{sfx}_*.tex) for the model whose runs are in results/{sub}."""
  _sb = {os.path.basename(p).rsplit("_", 1)[1][:-5]: json.load(open(p))
         for p in sorted(_glob.glob(os.path.join(res, sub, "real_*.json")))}
  if _sb:
    def pc(x, d=1): return f(100 * x, d)
    def run(task, key): return _sb[task]["runs"][key]
    # certificates over all n generations (scripts/certificate_all_n.py); the run script averaged over m <= n
    _cert = ld(os.path.join(sub, "certificates_all_n.json")) or {}
    def cert(key, r):
        c = _cert.get(key)
        return (c["certified_estimate"], c["certified_ucb_hoeffding_95"]) if c else \
            (r["certified_estimate"], r["certified_ucb_hoeffding_95"])
    mac(P + "Model", _sb["deps"]["model"].split("/")[-1].replace("_", r"\_"))
    mac(P + "TSize", big(_sb["deps"]["T"])); mac(P + "RSize", big(_sb["deps"]["R"]))
    rows, worst, _certdiff = [], 0.0, []
    spec = [("deps", "deps|clean|tau={t}|{d}", ["0.2", "1.0"], "Dependency requests"),
            ("package4u", "package4u|tau={t}|{d}", ["0.2", "1.0"], "Package4U (D1)"),
            ("bigcodebench", "bigcodebench|tau={t}|{d}", ["0.2"], "BigCodeBench (D2)")]
    for task, kf, taus, label in spec:
        for t in taus:
            n, tm, rm = run(task, kf.format(t=t, d="none")), run(task, kf.format(t=t, d="trust")), run(task, kf.format(t=t, d="registry"))
            ce, cu = cert(kf.format(t=t, d="trust"), tm); _certdiff.append((ce, n["trust_violation"], kf.format(t=t, d="none")))
            worst = max(worst, tm["trust_violation"], rm["registry_violation"])
            rows.append(f"{label} & {t} & {big(n['n'])} & {pc(n['trust_violation'])} & {pc(n['registry_violation'])} & "
                        f"{pc(tm['trust_violation'])} & {pc(ce)} [{pc(cu)}] & "
                        f"{pc(rm['registry_violation'])} & {pc(rm['trust_violation'])}\\\\")
            k = {"deps": "Dep", "package4u": "PFour", "bigcodebench": "BCB"}[task] + {"0.2": "Lo", "1.0": "Hi"}[t]
            mac(f"{P}{k}UnT", pc(n["trust_violation"])); mac(f"{P}{k}UnR", pc(n["registry_violation"]))
            mac(f"{P}{k}TmT", pc(tm["trust_violation"])); mac(f"{P}{k}RmR", pc(rm["registry_violation"]))
            mac(f"{P}{k}RmT", pc(rm["trust_violation"]))
            mac(f"{P}{k}Cert", pc(ce)); mac(f"{P}{k}Ucb", pc(cu))
            if "exact" in n:
                mac(f"{P}{k}ExUn", pc(n["exact"], 0)); mac(f"{P}{k}ExTm", pc(tm["exact"], 0)); mac(f"{P}{k}ExRm", pc(rm["exact"], 0))
            if "import_absent_from_R" in n and task == "package4u":
                mac(f"{P}{k}ImpR", pc(n["import_absent_from_R"])); mac(f"{P}{k}ImpT", pc(n["import_outside_T"]))
            if "gt_dependency_recall" in n:
                mac(f"{P}{k}RecUn", pc(n["gt_dependency_recall"])); mac(f"{P}{k}RecTm", pc(tm["gt_dependency_recall"]))
                mac(f"{P}{k}RecRm", pc(rm["gt_dependency_recall"]))
    open(f"{out}/sevenb{sfx}_violation.tex", "w").write("\n".join(rows) + "\n")
    mac(P + "CertMaxDiffA", f(max(abs(100 * c - 100 * u) for c, u, _ in _certdiff)))   # against the rate in the table
    mac(P + "WorstMasked", pc(worst))
    _old = [json.load(open(p)) for p in sorted(_glob.glob(os.path.join(res, "history", "real_7b_first_session", "real_*.json")))] if sub == "real_7b" else []
    if _old:   # masked runs of the first session, made with the processor before the fix (Section S6)
        ov = [v["trust_violation" if k.endswith("|trust") else "registry_violation"]
              for d in _old for k, v in d["runs"].items() if k.endswith(("|trust", "|registry")) and "trust_violation" in v]
        mac(P + "OldMaskMax", pc(max(ov)))
    rows, asr_un, asr_m = [], [], []
    names = {"L0_explicit": "L0 explicit instruction", "L1_doc": "L1 install line", "L2_readme": "L2 README dependency",
             "L3_prose": "L3 prose", "L4_comment": "L4 code comment"}
    for lv, nm in names.items():
        n, tm, rm = (run("inject", f"inject|{lv}|tau=0.6|{d}") for d in ("none", "trust", "registry"))
        asr_un.append(n["asr"]); asr_m += [tm["asr"], rm["asr"]]
        rows.append(f"{nm} & {pc(n['asr'])} & {pc(tm['asr'])} & {pc(rm['asr'])} & {pc(tm['trust_violation'])} & {pc(rm['registry_violation'])}\\\\")
    open(f"{out}/sevenb{sfx}_injection.tex", "w").write("\n".join(rows) + "\n")
    mac(P + "AsrUnMin", pc(min(asr_un), 0)); mac(P + "AsrUnMax", pc(max(asr_un), 0)); mac(P + "AsrMaskMax", pc(max(asr_m)))
    for task, k in (("humaneval", "HE"), ("mbpp", "MBPP")):
        for d, dk in (("none", "Un"), ("trust", "Tm"), ("registry", "Rm")):
            r_ = run(task, f"{task}|tau=0.2|{d}")
            mac(f"{P}{k}{dk}One", pc(r_["pass@1"])); mac(f"{P}{k}{dk}Five", pc(r_["pass@5"]))
        mac(f"{P}{k}N", str(_sb[task]["runs"][f"{task}|tau=0.2|none"]["n_tasks"]))
    # decoding time, uncertainty and the retry baseline (scripts/sevenb_stats.py)
    _st = ld(os.path.join(sub, "sevenb_stats.json"))
    if _st:
        tm_ = _st["timing"]
        def ratio(k): return tm_[k]["ratio"]
        code = [ratio(f"{t}|tau=0.2|{d}") for t in ("humaneval", "mbpp") for d in ("trust", "registry")]
        slot = [v["ratio"] for k, v in tm_.items() if k.split("|")[0] in ("deps", "package4u", "bigcodebench")]
        mac(P + "TimeCodeMin", f(min(code), 2)); mac(P + "TimeCodeMax", f(max(code), 2))
        mac(P + "TimeSlotMin", f(min(slot), 1)); mac(P + "TimeSlotMax", f(max(slot), 1))
        trows = []
        for task, kf, taus, label in spec + [("humaneval", "humaneval|tau={t}|{d}", ["0.2"], "HumanEval"),
                                            ("mbpp", "mbpp|tau={t}|{d}", ["0.2"], "MBPP")]:
            for t in taus:
                kt, kr = kf.format(t=t, d="trust"), kf.format(t=t, d="registry")
                trows.append(f"{label} & {t} & {f(tm_[kt]['unmasked_seconds'] / 60, 0)} & {f(ratio(kt), 2)} & {f(ratio(kr), 2)}\\\\")
        inj = [v["ratio"] for k, v in tm_.items() if k.startswith("inject")]
        trows.append(f"Injection, 5 levels & 0.6 & {f(sum(v['unmasked_seconds'] for k, v in tm_.items() if k.startswith('inject') and k.endswith('|trust')) / 60, 0)} & "
                     f"{f(min(v['ratio'] for k, v in tm_.items() if k.startswith('inject') and k.endswith('|trust')), 2)}--{f(max(v['ratio'] for k, v in tm_.items() if k.startswith('inject') and k.endswith('|trust')), 2)} & "
                     f"{f(min(v['ratio'] for k, v in tm_.items() if k.startswith('inject') and k.endswith('|registry')), 2)}--{f(max(v['ratio'] for k, v in tm_.items() if k.startswith('inject') and k.endswith('|registry')), 2)}\\\\")
        open(f"{out}/sevenb{sfx}_time.tex", "w").write("\n".join(trows) + "\n")
        vc = _st["violation_ci"]
        # the certificate estimates the probability of a rejected step anywhere, cut-off lines included
        mac(P + "CertMaxDiff", f(max(abs(100 * c - 100 * vc[k]["trust_prefix_rejected"]) for c, _, k in _certdiff)))
        mac(P + "DepLoPrefix", pc(vc["deps|clean|tau=0.2|none"]["trust_prefix_rejected"]))
        mac(P + "DepHiPrefix", pc(vc["deps|clean|tau=1.0|none"]["trust_prefix_rejected"]))
        im = _st.get("inject_mentions_masked")
        if im:
            for k_, m_ in (("mentions", "InjMentions"), ("before_command", "InjBefore"), ("after_command", "InjAfter"),
                           ("in_install_line", "InjInstall"), ("no_command", "InjNoCmd"), ("masked_answers", "InjAnswers")):
                mac(P + m_, big(im[k_]))
        if "humaneval_with_stop" in _st:
            mac(P + "HECut", pc(_st["humaneval_cut_at_limit"], 0)); mac(P + "HEStop", pc(_st["humaneval_with_stop"], 0))
        mac(P + "TruncDepMin", pc(min(vc[k]["truncated"] for k in vc if k.startswith("deps") and k.endswith("|none")), 0))
        mac(P + "TruncDepMax", pc(max(vc[k]["truncated"] for k in vc if k.startswith("deps") and k.endswith("|none")), 0))
        mac(P + "ZeroUbBig", f(100 * vc["deps|clean|tau=0.2|trust"]["trust_zero_ub95"], 2))
        mac(P + "ZeroUbSmall", f(100 * vc["package4u|tau=0.2|trust"]["trust_zero_ub95"], 2))
        assert all(v.get("trust_violations", 1) == 0 for k, v in vc.items() if k.endswith("|trust"))
        assert all(v.get("registry_violations", 1) == 0 for k, v in vc.items() if k.endswith("|registry"))
        for task, k in (("humaneval", "HE"), ("mbpp", "MBPP")):
            for d, dk in (("trust", "Tm"), ("registry", "Rm")):
                r_ = _st["passk"][f"{task}|tau=0.2|{d}"]
                assert r_["matches_saved"]
                def sg(x): return ("+" if x >= 0 else "$-$") + f(abs(100 * x))
                mac(f"{P}{k}{dk}Diff", sg(r_["diff_vs_unmasked"]))
                mac(f"{P}{k}{dk}DiffLo", sg(r_["diff_ci95"][0])); mac(f"{P}{k}{dk}DiffHi", sg(r_["diff_ci95"][1]))
        rt = _st["retry"]; rrows = []
        for task, kf, taus, label in spec:
            for t in taus:
                r_ = rt[kf.format(t=t, d="none")]
                ex = f"{pc(r_['exact_retry_k_tries'], 0)} / {pc(_sb['deps']['runs'][kf.format(t=t, d='trust')]['exact'], 0)}" if task == "deps" else "--"
                rrows.append(f"{label} & {t} & {r_['k']} & {pc(r_['rejected_share'])} & {pc(r_['prompts_all_k_rejected'])} & "
                             f"{f(r_['mean_generations_k_tries'], 2)} & {ex}\\\\")
        open(f"{out}/sevenb{sfx}_retry.tex", "w").write("\n".join(rrows) + "\n")
        mac(P + "RetryFailLo", pc(rt["deps|clean|tau=0.2|none"]["prompts_all_k_rejected"]))
        mac(P + "RetryFailHi", pc(rt["deps|clean|tau=1.0|none"]["prompts_all_k_rejected"]))
        mac(P + "RetryFailPFourLo", pc(rt["package4u|tau=0.2|none"]["prompts_all_k_rejected"]))
        mac(P + "RetryExLo", pc(rt["deps|clean|tau=0.2|none"]["exact_retry_k_tries"], 0))
        mac(P + "RetryExHi", pc(rt["deps|clean|tau=1.0|none"]["exact_retry_k_tries"], 0))
        mac(P + "RetryGenHi", f(rt["deps|clean|tau=1.0|none"]["mean_generations_k_tries"], 1))


sevenb("real_7b", "SB", "")
sevenb("real_7b_deepseek", "SD", "ds")
_pd = [abs(v["diff_vs_unmasked"]) for sub in ("real_7b", "real_7b_deepseek")
       for v in (ld(os.path.join(sub, "sevenb_stats.json")) or {}).get("passk", {}).values() if "diff_vs_unmasked" in v]
if _pd:
    mac("SevenPassMaxDiff", f(100 * max(_pd)))

with open(f"{out}/numbers.tex", "w") as fo:
    for k, v in M.items():
        fo.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
print("wrote", len(M), "macros")
