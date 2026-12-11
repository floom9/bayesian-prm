"""Empirical Bayes PRMs on the scale of the training observations."""

from collections import defaultdict
from itertools import combinations

import numpy as np
from scipy.linalg import cho_factor, cho_solve, solve_triangular
from scipy.optimize import brentq
from scipy.special import expit, gammaln
from scipy.stats import chi2, f

FLOOR = 1e-6
ETAS = (.25, .50, .75)
NU_GRID = (3, 5, 10, 30, np.inf)
LEVELS = np.array([.50, .60, .70, .80, .90, .95, .975, .99])


def solve(A, b):
    """Solve a system with a symmetric positive definite matrix."""
    return cho_solve(cho_factor((A + A.T) / 2, lower=True, check_finite=False),
                     b, check_finite=False)


def floor_covariance(A):
    values, vectors = np.linalg.eigh((A + A.T) / 2)
    return (vectors * np.maximum(values, FLOOR)) @ vectors.T


def regularize(A, eta):
    A = floor_covariance(A)
    return floor_covariance(eta * A + (1 - eta) * np.diag(np.diag(A)))


def grouped_rows(keys):
    groups = defaultdict(list)
    for index, key in enumerate(keys):
        groups[key].append(index)
    return groups


def fit_ir(X, units, eta=None):
    """Separate IR fit. eta=None gives the diagonal workflow A."""
    groups = [X[ids] for ids in grouped_rows(units).values()]
    counts = np.array([len(group) for group in groups])
    df = sum(counts - 1)
    if df <= 0 or len(groups) < 2:
        raise ValueError("IR estimation requires repeated acquisitions and multiple units")
    means = np.stack([group.mean(0) for group in groups])
    residuals = [group - mean for group, mean in zip(groups, means)]
    mu = means.mean(0)
    if eta is None:
        w = np.maximum(sum((z*z).sum(0) for z in residuals) / df, FLOOR)
        b = np.maximum(means.var(0, ddof=1) - w*np.mean(1/counts), FLOOR)
        return dict(mu=mu, B=np.diag(b), W=np.diag(w))
    W = regularize(floor_covariance(sum(z.T @ z for z in residuals) / df), eta)
    centered = means - mu
    B = centered.T @ centered / (len(groups) - 1) - W*np.mean(1/counts)
    return dict(mu=mu, B=regularize(floor_covariance(B), eta), W=W)


def fit_visit(X, units, visits, eta=None, *, matrix_diagonal=False):
    """Visit-aware fit. The NHANES diagonal fit uses the matrix method at eta=0."""
    by_visit = grouped_rows(zip(units, visits))
    if matrix_diagonal:
        eta = 0.
    by_unit = defaultdict(list)
    residuals = []
    for (unit, visit), index in by_visit.items():
        group = X[index]
        mean = group.mean(0)
        by_unit[unit].append((visit, mean, len(group)))
        residuals.append(group - mean)
    df = sum(len(z) - 1 for z in residuals)
    if df <= 0 or len(by_unit) < 2:
        raise ValueError("Visit estimation requires within-visit replication and multiple units")

    diagonal = eta is None
    if diagonal:
        E0 = sum((z*z).sum(0) for z in residuals) / df
    else:
        E0 = floor_covariance(sum(z.T @ z for z in residuals) / df)
    pairs = []
    for unit in by_unit.values():
        unit.sort(key=lambda t: t[0])
        for (_, ma, na), (_, mb, nb) in combinations(unit, 2):
            d = ma - mb
            product = d*d if diagonal else np.outer(d, d)
            pairs.append(.5 * (product - E0*(1/na + 1/nb)))
    if not pairs:
        raise ValueError("Visit estimation requires a unit with two visits")
    C0 = np.mean(pairs, axis=0)
    states, noise = [], []
    if diagonal:
        C = np.maximum(C0, FLOOR)
        for group in by_unit.values():
            means = np.stack([m for _, m, _ in group])
            counts = np.array([n for _, _, n in group])
            R = C + E0/counts[:, None]
            precision = (1/R).sum(0)
            states.append((means/R).sum(0)/precision)
            noise.append(1/precision)
        states = np.stack(states)
        B = states.var(0, ddof=1) - np.mean(noise, axis=0)
        return dict(mu=states.mean(0), B=np.diag(np.maximum(B, FLOOR)),
                    C=np.diag(C), E=np.diag(np.maximum(E0, FLOOR)))

    E = regularize(E0, eta)
    C = regularize(floor_covariance(C0), eta)
    I = np.eye(X.shape[1])
    for group in by_unit.values():
        precision = np.zeros_like(I)
        rhs = np.zeros(len(I))
        for _, mean, n in group:
            inverse = solve(C + E/n, I)
            precision += inverse
            rhs += inverse @ mean
        H = solve(precision, I)
        states.append(H @ rhs)
        noise.append(H)
    states = np.stack(states)
    mu = states.mean(0)
    centered = states - mu
    B = centered.T @ centered / (len(states) - 1) - np.mean(noise, axis=0)
    return dict(mu=mu, B=regularize(floor_covariance(B), eta), C=C, E=E)


def matched_ir(par):
    return dict(mu=par["mu"], B=par["B"], W=par["C"] + par["E"])


def predict(groups, par, ell=1, model="personalized"):
    """Return m, S and posterior V for a new-visit individual or mean target."""
    B, mu = par["B"], par["mu"]
    if "W" in par:
        future = par["W"]/ell
    else:
        C, E = par["C"], par["E"]
        future = C + E/ell
    if model == "population":
        return mu, B + future, None
    if model == "unshrunk":
        if "W" in par:
            raise ValueError("The unshrunk visit-aware control requires C and E")
        baseline = np.concatenate(groups)
        k = len(baseline)
        visit_weights = sum((len(group)/k)**2 for group in groups)
        return baseline.mean(0), future + visit_weights*C + E/k, None

    I = np.eye(len(B))
    Bi = solve(B, I)
    precision = Bi.copy()
    rhs = Bi @ mu
    if "W" in par:
        baseline = np.concatenate(groups)
        Wi = solve(par["W"], I)
        precision += len(baseline)*Wi
        rhs += Wi @ baseline.sum(0)
    else:
        for group in groups:
            Ri = solve(C + E/len(group), I)
            precision += Ri
            rhs += Ri @ group.mean(0)
    V = solve(precision, I)
    return V @ rhs, floor_covariance(V + future), V


def predict_single_visit(base, par, ell=1, independent=False):
    """Batched version for eye x acquisition x biomarker arrays in simulation."""
    B, C, E, mu = (par[t] for t in ("B", "C", "E", "mu"))
    k = base.shape[1]
    I = np.eye(len(B))
    R = (C + E)/k if independent else C + E/k
    Bi, Ri = solve(B, I), solve(R, I)
    V = solve(Bi + Ri, I)
    m = (base.mean(1) @ Ri.T + Bi @ mu) @ V.T
    S = floor_covariance(V + (C + E)/ell if independent else V + C + E/ell)
    return m, S, V


def back_transform(par, center, scale):
    return dict(mu=center + scale*par["mu"],
                **{name: scale[:, None]*matrix*scale[None, :]
                   for name, matrix in par.items() if name != "mu"})


def radial_score(y, m, S):
    lower = np.linalg.cholesky(S)
    residual = solve_triangular(lower, np.atleast_2d(y-m).T, lower=True,
                               check_finite=False)
    return (residual*residual).sum(0), 2*np.log(np.diag(lower)).sum()


def nlpd(d, logdet, p, a=1., nu=np.inf):
    """Negative joint log predictive density divided by p. a*S is t shape."""
    if np.isinf(nu):
        return .5*np.log(2*np.pi) + logdet/(2*p) + .5*np.log(a) + d/(2*p*a)
    return (-gammaln((nu+p)/2) + gammaln(nu/2) + (p/2)*np.log(nu*np.pi)
            + logdet/2 + (p/2)*np.log(a) + ((nu+p)/2)*np.log1p(d/(nu*a)))/p


def cutoff(p, levels=LEVELS, a=1., nu=np.inf):
    return a*(chi2.ppf(levels, p) if np.isinf(nu) else p*f.ppf(levels, p, nu))


def log_volume(logdet, p, threshold):
    return p/2*np.log(np.pi) - gammaln(p/2 + 1) + p/2*np.log(threshold) + logdet/2


def coverage(d, p, levels=LEVELS, a=1., nu=np.inf):
    return np.asarray(d)[..., None] <= cutoff(p, levels, a, nu)


def calibration_error(aggregate_coverage, levels=LEVELS):
    return np.abs(aggregate_coverage - levels).mean(axis=-1)


def profile_scale(d, weights, p, nu):
    total = weights.sum()
    if np.isinf(nu):
        return float(weights @ d/(p*total))
    positive = d > 0
    mass = weights[positive].sum()
    if mass <= p*total/(nu+p):
        raise ValueError("Student-t profile has no finite positive optimum")
    if np.all(d == d[0]):
        return float(d[0]/p)
    lo = (d.min()/p if positive.all() else
          d[positive].min()*((nu+p)*mass-p*total)/(2*p*total*nu))
    hi = d.max()/p
    logd = np.log(d, out=np.full_like(d, -np.inf), where=positive)

    def derivative(loga):
        return .5*(total - (nu+p)/p*np.sum(weights*expit(logd - np.log(nu) - loga)))

    root, result = brentq(derivative, np.log(lo), np.log(hi), xtol=1e-12,
                          rtol=1e-12, maxiter=200, full_output=True)
    if not result.converged or abs(derivative(root)) >= 1e-9:
        raise RuntimeError("Student-t profile failed the convergence check")
    return float(np.exp(root))


def recalibrate(d, logdet, weights, p, *, gaussian_only=False):
    """Return the scalar Gaussian scale and the selected radial (scale, nu)."""
    d, logdet, weights = map(lambda x: np.asarray(x, dtype=float), (d, logdet, weights))
    if not (len(d) and np.isfinite(d).all() and (d >= 0).all()
            and np.isfinite(logdet).all() and np.isfinite(weights).all()
            and (weights > 0).all()):
        raise ValueError("Invalid training-side recalibration predictions")
    candidates = []
    for nu in ((np.inf,) if gaussian_only else NU_GRID):
        a = profile_scale(d, weights, p, nu)
        if not (a > 0 and np.isfinite(a)):
            raise ValueError("Invalid calibration scale")
        candidates.append((a, nu, np.average(nlpd(d, logdet, p, a, nu), weights=weights)))
    best = min(candidate[2] for candidate in candidates)
    a, nu, _ = max((candidate for candidate in candidates if candidate[2] <= best + 1e-10),
                   key=lambda candidate: candidate[1])
    return candidates[-1][0], (a, nu)
