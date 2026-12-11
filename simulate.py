"""Generate the Gaussian experiments in Table 4 from fixed random streams."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
from pathlib import Path
import time

import numpy as np
import pandas as pd
from scipy.stats import chi2
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

import prm

ALLOCATION_SEED = 20260908
WORKFLOW_SEED = 2026100503
REPLICATES = 200
TEST_PARTICIPANTS = 300
CELLS = [(p, n, "correlated") for p in (2, 10) for n in (30, 60, 120)]
CELLS += [(10, 60, "diagonal"), (10, 60, "zero_visit")]


def allocation_replicate(rep):
    """Five biomarkers, paired training eyes and 300 independent test eyes."""
    p, N = 5, 60
    # The original seed includes the complete scenario tuple.
    scenario = (p, N, .5, "gaussian", False, False)
    text = "|".join(map(str, (ALLOCATION_SEED, *scenario, rep)))
    seed = int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], "little") % (2**32-1)
    rng = np.random.default_rng(seed)
    B, C, E = (.5*np.eye(p), .25*np.eye(p), .25*np.eye(p))

    def normal(cov, shape):
        return rng.multivariate_normal(np.zeros(p), cov, size=shape)

    theta = normal(B/2, N)[:, None] + normal(B/2, (N, 2))
    training, units, visits = [], [], []
    for i in range(N):
        for eye in range(2):
            for v in range(2):
                training.extend(theta[i, eye] + normal(C, 1)[0] + normal(E, 4))
                units.extend([2*i + eye]*4)
                visits.extend([v]*4)
    fit = prm.fit_visit(np.array(training), units, visits)
    b, c, e = (np.diag(fit[name]) for name in ("B", "C", "E"))
    rows = []
    for k in (1, 2, 4, 8):
        allocations = [(k,)] if k == 1 else [(k,), (k//2, k//2), (1,)*k]
        for counts in allocations:
            state = normal(B, TEST_PARTICIPANTS)
            bases = [state[:, None] + normal(C, TEST_PARTICIPANTS)[:, None]
                     + normal(E, (TEST_PARTICIPANTS, n)) for n in counts]
            future = state + normal(C, TEST_PARTICIPANTS) + normal(E, TEST_PARTICIPANTS)
            # Advance the archived stream through the additional baseline-visit target.
            normal(E, TEST_PARTICIPANTS)
            if k != 4:
                continue
            means = np.stack([g.mean(1) for g in bases], axis=1)
            n = np.asarray(counts)

            def score(mu, b, R, future_variance):
                V = 1/(1/b + (1/R).sum(0))
                m = V*(mu/b + (means/R).sum(1))
                S = V + future_variance
                radii = ((future-m)**2/S).sum(1)
                return m, radii, prm.nlpd(radii, np.log(S).sum(), p)

            m, d, loss = score(fit["mu"], b, c+e/n[:, None], c+e)
            _, _, known = score(0., .5, (.25+.25/n[:, None])*np.ones(p), .5)
            _, _, independent = score(0., .5, (.5/n[:, None])*np.ones(p), .5)
            # Expected loss under the isotropic generating model, per biomarker.
            R0 = .5/k
            V0 = 1/(1/.5 + 1/R0)
            S0 = V0 + .5
            S = 1/(1/.5 + np.sum(1/(.25 + .25/n))) + .5
            omega = np.sum(n*(n-1))/k**2
            delta = omega*(V0/R0)**2*.25
            rows.append(dict(allocation="+".join(map(str, counts)),
                             state_mse=np.mean((m-state)**2), nlpd=loss.mean(),
                             coverage=np.mean(d <= chi2.ppf(.95, p)),
                             excess_theory=.5*(delta/S0 + np.log(S0/S)),
                             excess_empirical=(independent-known).mean()))
    return rows


def truth(p, mechanism):
    I = np.eye(p)
    distance = np.abs(np.arange(p)[:, None]-np.arange(p))
    C, E = .2*I, .3*I
    if mechanism == "correlated":
        C, E = .2*.55**distance, .3*.35**distance
    if mechanism == "zero_visit":
        C, E = np.zeros_like(I), .5*I
    return dict(mu=np.zeros(p), B=.5*I, C=C, E=E)


def gaussian(rng, cov, size=()):
    shape = (*((size,) if isinstance(size, int) else size), len(cov))
    if not np.any(cov):
        return np.zeros(shape)
    return rng.standard_normal(shape) @ np.linalg.cholesky(cov).T


def workflow_training(rng, par, N):
    stable = np.eye(len(par["mu"]))/4
    theta = gaussian(rng, stable, N)[:, None] + gaussian(rng, stable, (N, 2))
    observations, people, units, visits, validation = [], [], [], [], []
    for i in range(N):
        for e in range(2):
            first = len(observations)
            for v in range(2):
                visit = gaussian(rng, par["C"])
                n = int(rng.integers(2, 7))
                xx = theta[i, e] + visit + gaussian(rng, par["E"], n)
                if v == 1:
                    validation.append((first, len(observations), n))
                observations.extend(xx)
                people.extend([i]*n)
                units.extend([2*i + e]*n)
                visits.extend([v]*n)
    return (np.stack(observations), np.array(people), np.array(units),
            np.array(visits), validation)


def workflow_test(rng, par):
    N = TEST_PARTICIPANTS
    p = len(par["mu"])
    stable = np.eye(p)/4
    theta = gaussian(rng, stable, N)[:, None] + gaussian(rng, stable, (N, 2))
    visit = gaussian(rng, par["C"], (N, 2, 2))
    acquisition = gaussian(rng, par["E"], (N, 2, 2, 4))
    data = theta[:, :, None, None] + visit[:, :, :, None] + acquisition
    return data[:, :, 0].reshape(N*2, 4, p), data[:, :, 1].reshape(N*2, 4, p)


def select_eta(X, people, units, visits, validation, N):
    scores = {eta: [] for eta in prm.ETAS}
    # In the archived run, zero-padded string labels have this same order.
    for train, val in KFold(4, shuffle=True, random_state=17).split(np.arange(N)):
        mask = np.isin(people, train)
        Z = StandardScaler().fit(X[mask]).transform(X)
        records = [validation[2*i+e] for i in val for e in range(2)]
        base = Z[[first for first, _, _ in records], None, :]
        query = np.concatenate([Z[start:start+n] for _, start, n in records])
        counts = [n for _, _, n in records]
        pid = np.repeat(np.repeat(np.arange(len(val)), 2), counts)
        for eta in prm.ETAS:
            par = prm.fit_visit(Z[mask], units[mask], visits[mask], eta)
            mean, S, _ = prm.predict_single_visit(base, par)
            d, ld = prm.radial_score(query, np.repeat(mean, counts, axis=0), S)
            losses = prm.nlpd(d, ld, X.shape[1])
            scores[eta].append(np.mean(np.bincount(pid, weights=losses)/np.bincount(pid)))
    return min(prm.ETAS, key=lambda eta: np.mean(scores[eta]))


def workflow_replicate(args):
    cell, rep = args
    p, N, mechanism = CELLS[cell]
    generators = [np.random.default_rng(np.random.SeedSequence(
        [WORKFLOW_SEED, cell, rep, stream]).generate_state(1, dtype=np.uint64)[0])
        for stream in (0, 1)]
    par = truth(p, mechanism)
    X, people, units, visits, validation = workflow_training(generators[0], par, N)
    eta = select_eta(X, people, units, visits, validation, N)
    scaler = StandardScaler().fit(X)
    fitted = prm.back_transform(
        prm.fit_visit(scaler.transform(X), units, visits, eta), scaler.mean_, scaler.scale_)
    base, future = workflow_test(generators[1], par)
    rows = []
    for k in (1, 4):
        for ell in (1, 4):
            observed = future if ell == 1 else future.mean(1)[:, None]
            metrics = {}
            for name, components, independent in [
                ("known", par, False), ("visit", fitted, False), ("matched_ir", fitted, True),
            ]:
                m, S, _ = prm.predict_single_visit(base[:, :k], components, ell, independent)
                n = observed.shape[1]
                d, ld = prm.radial_score(observed.reshape(-1, p), np.repeat(m, n, axis=0), S)
                cut = chi2.ppf(.95, p)
                metrics[name] = dict(S=S,
                    nlpd=prm.nlpd(d, ld, p).reshape(TEST_PARTICIPANTS, 2, n).mean((1, 2)).mean(),
                    coverage=(d <= cut).reshape(TEST_PARTICIPANTS, 2, n).mean((1, 2)).mean(),
                    log_volume=prm.log_volume(ld, p, cut))
            visit, ir, known = (metrics[name] for name in ("visit", "matched_ir", "known"))
            rows.append(dict(p=p, N=N, mechanism=mechanism, k=k, ell=ell,
                             nlpd_ir=ir["nlpd"], nlpd_visit=visit["nlpd"],
                             coverage_ir=ir["coverage"], coverage_visit=visit["coverage"],
                             log_volume_ratio=visit["log_volume"]-ir["log_volume"],
                             covariance_error=np.linalg.norm(visit["S"]-known["S"], "fro")
                             / np.linalg.norm(known["S"], "fro"),
                             excess_nlpd=visit["nlpd"]-known["nlpd"]))
    return rows


def table4(replicates=REPLICATES, jobs=1):
    tasks = [(cell, rep) for cell in range(len(CELLS)) for rep in range(replicates)]
    with threadpool_limits(limits=1):
        if jobs == 1:
            allocation = list(map(allocation_replicate, range(replicates)))
            workflow = list(map(workflow_replicate, tasks))
        else:
            with ProcessPoolExecutor(max_workers=jobs) as pool:
                allocation = list(pool.map(allocation_replicate, range(replicates), chunksize=4))
                workflow = list(pool.map(workflow_replicate, tasks, chunksize=4))
    panels = pd.DataFrame([row for rep in allocation for row in rep])
    a = panels.groupby("allocation", sort=False).mean().reset_index()
    panels = pd.DataFrame([row for rep in workflow for row in rep])
    summary = panels.groupby(["p", "N", "mechanism", "k", "ell"]).mean().reset_index()
    summary["volume_ratio"] = np.exp(summary.log_volume_ratio)
    focus = summary.query("p == 10 and k == 4 and mechanism == 'correlated'")
    b = focus[focus.N.eq(60)][["ell", "nlpd_ir", "nlpd_visit", "coverage_ir",
                              "coverage_visit", "volume_ratio"]]
    c = focus[["N", "ell", "covariance_error", "excess_nlpd", "coverage_visit"]].copy()
    # Table 4(c) displays covariance error only for the individual-acquisition target.
    c.loc[c.ell.ne(1), "covariance_error"] = np.nan
    return a, b, c


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="directory for generated results")
    parser.add_argument("--jobs", type=int, default=1, help="local worker processes")
    parser.add_argument("--replicates", type=int, default=REPLICATES, help="lower only for a smoke run")
    args = parser.parse_args()
    if args.replicates < 1 or args.jobs < 1:
        parser.error("replicates and jobs must be positive")
    if args.out.resolve().is_relative_to(Path(__file__).resolve().parent):
        parser.error("write generated results outside the source folder")
    start = time.perf_counter()
    args.out.mkdir(parents=True, exist_ok=True)
    for letter, result in zip("abc", table4(args.replicates, args.jobs)):
        result.to_csv(args.out/f"table4{letter}.csv", index=False)
        print(f"Table 4({letter})\n{result.to_string(index=False)}\n")
    print(f"Completed in {time.perf_counter()-start:.1f} seconds.")


if __name__ == "__main__":
    main()
