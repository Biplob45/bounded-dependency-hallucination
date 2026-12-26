"""Stackelberg model of the slopsquatting economy (paper Sec. VI).

Leader (defender community) commits to (s, a):
  s in [0,1]  : install-gate coverage = share of installs that pass a trust gate enforcing T;
  a >= 0      : trust-admission age (days) a newly registered name must survive before entering T.
Follower (squatters) choose which hallucinated names to register.  Name i receives installs at
rate d_i (per day) from developers who copy LLM suggestions.  A squat is detected and removed
with hazard mu (per day).  phi = share of LLM users whose decoder is T-constrained, rho = slot
recall of those decoders, gamma >= 1 = amplification of an admitted squat under registry/
trust-constrained decoding (Theorem 5).  v = attacker value per compromised install,
c = cost per squat (registration, infrastructure, account), both in the same currency; only
c/v matters.

Revenue of squat i (closed form, Lemma 6):
  R_i = v d_i / mu * [ e0 (1 - exp(-mu a)) + e1 exp(-mu a) ],
  e0 = (1 - s)(1 - phi rho)               (before admission: gate + constrained decoders block)
  e1 = (1 - phi rho) + phi rho gamma      (after admission: gate passes, decoders may amplify)
Squat i is profitable iff d_i > theta(s,a) = c mu / (v * E(s,a)), E = bracket above.
"""
import math
import numpy as np


def exposure(s, a, mu, phi, rho, gamma):
    e0 = (1 - s) * (1 - phi * rho)
    e1 = (1 - phi * rho) + phi * rho * gamma
    w = math.exp(-mu * a)
    return e0 * (1 - w) + e1 * w


def threshold(s, a, p):
    E = exposure(s, a, p["mu"], p["phi"], p["rho"], p["gamma"])
    return math.inf if E <= 0 else p["c_over_v"] * p["mu"] / E


def zipf_demand(n, d1, alpha):
    return d1 * np.arange(1, n + 1, dtype=float) ** (-alpha)


def attacker_best_response(s, a, d, p):
    """Set of names (indices) squatted in equilibrium = all names above the threshold."""
    th = threshold(s, a, p)
    return np.nonzero(d > th)[0]


def defender_loss(s, a, d, p, kappa_fn):
    """Expected per-day loss of the defender community at (s,a) given the attacker's best response.
    harm h per compromised install; gate deployment cost K*s^2; utility cost of the aging rule
    lam_u * (1 - kappa(a)) where kappa(a) = share of legitimate install demand on names older than a."""
    sq = attacker_best_response(s, a, d, p)
    E = exposure(s, a, p["mu"], p["phi"], p["rho"], p["gamma"])
    # steady-state expected compromised installs per day from active squats (renewal argument:
    # each squat earns d_i*E over expected lifetime 1/mu and is re-registered after removal)
    compromised = float(d[sq].sum() * E)
    return (p["harm"] * compromised + p["K"] * s ** 2 + p["lam_u"] * (1 - kappa_fn(a)),
            len(sq), compromised)


def solve_stackelberg(d, p, kappa_fn, s_grid=None, a_grid=None):
    """Bi-level solve by exhaustive grid over the leader's commitment (the follower's best
    response is a closed-form threshold rule, so the inner problem is exact)."""
    s_grid = np.linspace(0, 1, 101) if s_grid is None else s_grid
    a_grid = np.array([0, 1, 3, 7, 14, 30, 60, 90, 180]) if a_grid is None else a_grid
    best = None
    table = []
    for a in a_grid:
        for s in s_grid:
            L, n, comp = defender_loss(s, a, d, p, kappa_fn)
            table.append((float(s), float(a), L, n, comp))
            if best is None or L < best[2]:
                best = (float(s), float(a), L, n, comp)
    return best, table


def zero_squat_coverage(a, d1, p):
    """Smallest s such that no name is profitable (theta >= d1).  Closed form (Proposition 7):
    E(s,a) <= c mu / (v d1)  <=>  s >= 1 - [c mu/(v d1) - e1 w] / [(1-phi rho)(1-w)]."""
    w = math.exp(-p["mu"] * a)
    e1 = (1 - p["phi"] * p["rho"]) + p["phi"] * p["rho"] * p["gamma"]
    target = p["c_over_v"] * p["mu"] / d1
    if (1 - p["phi"] * p["rho"]) * (1 - w) <= 0:
        return 0.0 if e1 * w <= target else math.inf
    s = 1 - (target - e1 * w) / ((1 - p["phi"] * p["rho"]) * (1 - w))
    if s <= 0:
        return 0.0
    return s if s <= 1 else math.inf      # inf: no coverage suffices at this aging period


def n_squats_closed_form(s, a, d1, alpha, n_max, p):
    """Continuous approximation N*(s,a) = min(n_max, (d1/theta)^(1/alpha))."""
    th = threshold(s, a, p)
    if th == math.inf or th >= d1:
        return 0.0
    return min(n_max, (d1 / th) ** (1 / alpha))


def best_response_dynamics(d, p, s, a, n_attackers=200, periods=400, seed=0,
                           cv_sigma=1.0):
    """Agent-based check of the equilibrium prediction with heterogeneous squatters.
    Each attacker j has cost-to-value ratio cv_j ~ LogNormal(log c_over_v, cv_sigma).
    Each period (1 day): active squats are removed with prob 1-exp(-mu); every attacker
    best-responds by registering the most valuable *unclaimed* name whose expected profit
    is positive for it (first-come registry); names keep their age for the admission rule.
    Returns the time-averaged number of active squats over the last half of the run."""
    rng = np.random.default_rng(seed)
    cv = np.exp(np.log(p["c_over_v"]) + cv_sigma * rng.standard_normal(n_attackers))
    E = exposure(s, a, p["mu"], p["phi"], p["rho"], p["gamma"])
    n = len(d)
    owner = -np.ones(n, dtype=int)
    hist = []
    removal = 1 - math.exp(-p["mu"])
    for t in range(periods):
        active = np.nonzero(owner >= 0)[0]
        if len(active):
            gone = active[rng.random(len(active)) < removal]
            owner[gone] = -1
        free = np.nonzero(owner < 0)[0]
        order = rng.permutation(n_attackers)
        fi = 0
        # free names sorted by demand (d is descending), attackers in random order take the best
        for j in order:
            while fi < len(free) and owner[free[fi]] >= 0:
                fi += 1
            if fi >= len(free):
                break
            i = free[fi]
            if d[i] * E / p["mu"] > cv[j]:      # expected revenue / v  >  c / v
                owner[i] = j
                fi += 1
        hist.append(int((owner >= 0).sum()))
    return float(np.mean(hist[periods // 2:]))
