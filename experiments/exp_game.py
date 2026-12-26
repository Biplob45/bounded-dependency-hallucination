"""Stackelberg squatting-game experiments (paper Sec. VI / VIII-D).
Usage: python exp_game.py ../data/pypi_meta.jsonl ../data/top-pypi.json ../results/game.json [gamma] [alpha_proxy]
All calibration constants are listed in CAL with their public source; constants with no public
figure are marked ASSUMED and swept in the sensitivity analysis."""
import json, math, sys, os, datetime
import numpy as np
from scipy import stats
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "code"))
from depbound.game import (zipf_demand, threshold, exposure, solve_stackelberg, zero_squat_coverage,
                           n_squats_closed_form, best_response_dynamics, attacker_best_response)

CAL = {
    # Lanyado (Lasso Security, 2024-03-28): empty 'huggingface-cli' squat > 30,000 downloads in ~3 months
    "d1_per_day": 30000 / 90.0,
    # Spracklen et al. (USENIX Sec 2025): 205,474 unique hallucinated package names
    "n_names": 205474,
    # PyPI 2025 year in review: 66% of malware reports handled within 4 h, 92% within 24 h.
    # Detection delay before a report is not public -> ASSUMED base expected lifetime 2 days.
    "mean_lifetime_days": 2.0,
    "c_over_v": 100.0,        # ASSUMED: cost of one squat = value of 100 compromised installs
    "phi": 0.0,               # share of users with T-constrained decoders (today ~0); scenario 0.5
    "rho": 1.0,               # slot recall of those decoders (overwritten by measured value if given)
    "harm": 1.0, "K": 50.0, "lam_u": 100.0,   # ASSUMED defender weights (normalised units/day)
}


def kappa_from_pypi(meta_path, top_path, now="2026-12-12"):
    """kappa(a) = share of 30-day download volume (top-15k projects) going to projects whose first
    upload is at least a days old: the legitimate demand an aging rule a would still admit."""
    dl = {r["project"]: r["download_count"] for r in json.load(open(top_path))["rows"]}
    t_now = datetime.datetime.fromisoformat(now + "T00:00:00+00:00")
    ages, w = [], []
    for l in open(meta_path):
        m = json.loads(l)
        if not m.get("first_upload"):
            continue
        t = datetime.datetime.fromisoformat(m["first_upload"].replace("Z", "+00:00"))
        ages.append((t_now - t).days); w.append(dl.get(m["name"], 0))
    ages, w = np.array(ages), np.array(w, dtype=float)
    def kappa(a):
        return float(w[ages >= a].sum() / w.sum())
    proj_share = lambda a: float((ages >= a).mean())
    return kappa, proj_share, ages


def main():
    meta, top, out = sys.argv[1], sys.argv[2], sys.argv[3]
    gamma = float(sys.argv[4]) if len(sys.argv) > 4 else 1.0
    alpha_proxy = float(sys.argv[5]) if len(sys.argv) > 5 else None
    kappa, proj_share, ages = kappa_from_pypi(meta, top)
    res = {"calibration": CAL, "gamma_measured": gamma, "alpha_proxy": alpha_proxy}
    res["kappa_curve"] = {a: {"download_share": kappa(a), "project_share": proj_share(a)}
                          for a in [0, 1, 3, 7, 14, 30, 60, 90, 180, 365]}
    mu = 1.0 / CAL["mean_lifetime_days"]
    base = dict(c_over_v=CAL["c_over_v"], mu=mu, phi=CAL["phi"], rho=CAL["rho"], gamma=gamma,
                harm=CAL["harm"], K=CAL["K"], lam_u=CAL["lam_u"])
    alphas = [0.6, 0.8, 1.0, 1.2] + ([alpha_proxy] if alpha_proxy else [])
    d1 = CAL["d1_per_day"]

    # (1) zero-squat coverage threshold s*(a), for phi in {0, 0.5}
    res["zero_squat_threshold"] = {}
    for phi in [0.0, 0.5]:
        p = dict(base, phi=phi)
        res["zero_squat_threshold"][str(phi)] = {a: zero_squat_coverage(a, d1, p) for a in [0, 1, 3, 7, 14, 30, 90]}

    # (2) equilibrium squat count vs coverage (theory) and agent-based simulation
    n_sim = 5000
    d_sim = zipf_demand(n_sim, d1, 1.0)
    rows = []
    rng = np.random.default_rng(1)
    for a in [0, 3, 7, 30]:
        for s in [0.0, 0.2, 0.4, 0.6, 0.8, 0.9, 0.95, 0.99]:
            p = dict(base)
            sim = best_response_dynamics(d_sim, p, s, a, n_attackers=200, periods=300, seed=int(rng.integers(1e9)))
            # theory for the heterogeneous population: cheapest attacker's threshold, times the
            # renewal occupancy (expected lifetime / (lifetime + 1 day re-registration lag))
            cv_min = np.exp(np.log(p["c_over_v"]) + 1.0 * np.random.default_rng(0).standard_normal(200)).min()
            th = cv_min * p["mu"] / exposure(s, a, p["mu"], p["phi"], p["rho"], p["gamma"])
            n_th = float((d_sim > th).sum())
            occ = (1 / p["mu"]) / (1 / p["mu"] + 1.0)
            rows.append(dict(a=a, s=s, n_theory=n_th, n_theory_occ=n_th * occ, n_sim=sim))
    res["abm_vs_theory"] = rows
    th_arr = np.array([r["n_theory_occ"] for r in rows]); sim_arr = np.array([r["n_sim"] for r in rows])
    res["abm_corr"] = {"pearson": float(stats.pearsonr(th_arr, sim_arr)[0]),
                       "spearman": float(stats.spearmanr(th_arr, sim_arr)[0]),
                       "median_abs_rel_err": float(np.median(np.abs(sim_arr - th_arr) / np.maximum(th_arr, 1)))}

    # (3) Stackelberg optimum under base calibration, for several alpha (n = 205,474 names)
    res["stackelberg"] = {}
    for alpha in alphas:
        d = zipf_demand(CAL["n_names"], d1, alpha)
        for phi in [0.0, 0.5]:
            p = dict(base, phi=phi)
            best, table = solve_stackelberg(d, p, kappa)
            nb = [t for t in table if t[0] == 0.0 and t[1] == 0]
            res["stackelberg"][f"alpha={alpha:.3f},phi={phi}"] = {
                "s_opt": best[0], "a_opt": best[1], "loss": best[2], "n_squats": best[3],
                "compromised_per_day": best[4], "no_defense_loss": nb[0][2], "no_defense_squats": nb[0][3],
                "no_defense_compromised": nb[0][4]}
            if alpha == 1.0 and phi == 0.0:
                res["stackelberg_table_alpha1"] = table

    # (4) sensitivity of the zero-squat threshold to the ASSUMED constants (a = 30 days)
    sens = []
    for cv in [1, 10, 100, 1000, 10000]:
        for life in [0.25, 1, 2, 7, 30]:
            p = dict(base, c_over_v=cv, mu=1 / life)
            sens.append(dict(c_over_v=cv, lifetime_days=life,
                             s_star_a0=zero_squat_coverage(0, d1, p), s_star_a7=zero_squat_coverage(7, d1, p),
                             s_star_a30=zero_squat_coverage(30, d1, p), s_star_a90=zero_squat_coverage(90, d1, p),
                             s_star_a180=zero_squat_coverage(180, d1, p)))
    res["sensitivity"] = sens
    json.dump(res, open(out, "w"), indent=1, default=lambda x: None if x == math.inf else x)
    print(json.dumps({k: res[k] for k in ["zero_squat_threshold", "abm_corr"]}, indent=1, default=str))
    for k, v in res["stackelberg"].items():
        print(k, {kk: (round(vv, 3) if isinstance(vv, float) else vv) for kk, vv in v.items()})
    print("kappa", {a: round(v["download_share"], 4) for a, v in res["kappa_curve"].items()})

if __name__ == "__main__":
    main()
