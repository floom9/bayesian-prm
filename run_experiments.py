"""Reproduce the biomedical comparisons from acquisition-level inputs."""

import argparse
from collections import defaultdict
from dataclasses import dataclass
import hashlib
from pathlib import Path
import random
import re

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

import prm

VOICE_FEATURES = [
    "Jitter(%)", "Jitter(Abs)", "Jitter:RAP", "Jitter:PPQ5", "Jitter:DDP",
    "Shimmer", "Shimmer(dB)", "Shimmer:APQ3", "Shimmer:APQ5", "Shimmer:APQ11",
    "Shimmer:DDA", "NHR", "HNR", "RPDE", "DFA", "PPE",
]
PRESSURES = ["systolic_bp", "diastolic_bp"]
KEYS = ["participant", "unit", "visit", "order"]


def hash_seed(value, size=8):
    return int.from_bytes(hashlib.sha256(value.encode()).digest()[:size], "little")


def load_parkinson(path):
    frame = pd.read_csv(path, dtype={"subject#": int})
    person = frame["subject#"]
    visit = frame["test_time"]
    rows = frame[VOICE_FEATURES].assign(participant=person.astype(str),
                                        unit=person.astype(str),
                                        visit=visit, order=np.arange(len(frame)))
    counts = frame.groupby("subject#").test_time.nunique()
    rng = np.random.default_rng(20260904)
    tie = dict(zip(counts.index, rng.random(len(counts))))
    loads, sizes, folds = [0]*5, [0]*5, {}
    for subject in sorted(counts.index, key=lambda i: (-counts[i], tie[i])):
        f = min(range(5), key=lambda j: (loads[j], sizes[j], j))
        folds[str(subject)] = f
        loads[f] += counts[subject]
        sizes[f] += 1
    return rows, VOICE_FEATURES, folds


def fixed_fields(data_path, layout_path, fields):
    """Read only the requested fields using the official SAS INPUT positions."""
    layout = {}
    in_input = False
    for line in layout_path.read_text(encoding="latin-1").splitlines():
        if line.strip().upper() == "INPUT":
            in_input = True
        elif in_input:
            if ";" in line:
                break
            match = re.fullmatch(r"\s*(\w+)\s+(\d+)(?:-(\d+))?\s*", line)
            if match:
                name, start, end = match.groups()
                layout[name.upper()] = slice(int(start)-1, int(end or start))
    positions = [layout[field] for field in fields]
    with data_path.open(encoding="latin-1") as source:
        for record in source:
            yield {field: record[pos].strip() for field, pos in zip(fields, positions)}


def nhanes_from_official(root):
    """Extract the linked adult MEC pairs from NHANES III fixed-width releases."""
    def locate(stem, extension):
        matches = [p for p in root.rglob("*") if p.name.lower() == f"{stem}.{extension}"]
        if len(matches) != 1:
            raise ValueError(f"Expected one official {stem}.{extension} under the input directory")
        return matches[0]

    def read(stem, fields):
        records = list(fixed_fields(locate(stem, "dat"), locate(stem, "sas"), ["SEQN", *fields]))
        index = {int(r["SEQN"]): r for r in records}
        if len(index) != len(records):
            raise ValueError(f"Duplicate record keys in {stem}")
        return index

    def bp_fields(prefix):
        return [f"{prefix}6{letter}{phase}" for letter in "GHI" for phase in (1, 3)]

    def bp(token):
        return float(token) if token != "888" and re.fullmatch(r"\d{1,3}", token) else np.nan

    exams = read("exam", ["DMPSTAT", "HSAGEIR", *bp_fields("PEP")])
    repeats = read("examse", ["MXRRDAYS", *bp_fields("PER")])
    adults = read("adult", ["HSAGEIR"])
    rows = []
    for subject in sorted(exams.keys() & repeats.keys()):
        first, later = exams[subject], repeats[subject]
        days = later["MXRRDAYS"]
        if first["DMPSTAT"] != "2" or days == "888" or not re.fullmatch(r"[+-]?\d+", days):
            continue
        age = [first["HSAGEIR"], adults.get(subject, {}).get("HSAGEIR", "")]
        for visit, record, prefix in [(1, first, "PEP"), (2, later, "PER")]:
            for order, letter in enumerate("GHI", 1):
                sbp, dbp = (bp(record[f"{prefix}6{letter}{phase}"]) for phase in (1, 3))
                rows.append(dict(SEQN=subject, visit=visit, reading_index=order,
                                 age_years=age[visit-1], systolic_bp=sbp, diastolic_bp=dbp,
                                 valid_bp_pair=np.isfinite([sbp, dbp]).all()))
    return pd.DataFrame(rows)


def load_nhanes(path):
    frame = nhanes_from_official(path) if path.is_dir() else pd.read_csv(path)
    frame = frame.loc[pd.to_numeric(frame.age_years, errors="coerce").ge(20)].copy()
    frame = frame.sort_values(["SEQN", "visit", "reading_index"])
    ids = sorted(map(int, frame.SEQN.unique()))
    random.Random(20260909).shuffle(ids)
    n = round(.75*len(ids))
    folds = {str(person): int(i >= n) for i, person in enumerate(ids)}
    columns = frame[PRESSURES].apply(pd.to_numeric)
    valid = frame.valid_bp_pair.astype(str).str.lower().isin(["true", "1"])
    columns.loc[~valid] = np.nan
    rows = columns.assign(participant=frame.SEQN.astype(str), unit=frame.SEQN.astype(str),
                          visit=frame.visit, order=frame.reading_index)
    return rows, PRESSURES, folds


def load_ldh(path, features, partition=None):
    """Read caller-supplied long-format data and optional private fold assignments."""
    if not features or set(features) & set(KEYS + ["fold"]):
        raise ValueError("Supply the biomarker columns using --features")
    rows = pd.read_csv(path, dtype={"participant": str, "unit": str})
    if partition is None and "fold" in rows:
        partition = rows[["participant", "fold"]].drop_duplicates()
    elif partition is not None:
        partition = pd.read_csv(partition, dtype={"participant": str})
    if partition is None:
        people = sorted(rows.participant.unique())
        folds = {people[i]: f
                 for f, (_, val) in enumerate(KFold(5, shuffle=True, random_state=17).split(people))
                 for i in val}
    else:
        if partition.participant.duplicated().any():
            raise ValueError("Each participant must have one outer fold")
        folds = dict(zip(partition.participant, partition.fold.astype(int)))
    if not set(rows.participant) <= set(folds):
        raise ValueError("Some participants are missing an outer fold")
    return rows, features, folds


@dataclass(frozen=True)
class Case:
    person: str
    groups: tuple
    future: tuple


def earliest_allocation(visits, allocation):
    """Use the first remaining occasion with enough recordings for each group."""
    groups = []
    first = 0
    for count in allocation:
        for j in range(first, len(visits)):
            if len(visits[j][1]) >= count:
                groups.append(visits[j][1][:count])
                first = j+1
                break
        else:
            return None
    return tuple(groups), first-1


def build_design(rows, valid, dataset):
    """Construct baseline groups and future targets before fitting any model."""
    cases = defaultdict(list)

    def add(person, baseline, future, experiment, cohort, allocation):
        if not future:
            return
        k = sum(map(len, baseline))
        for target in ("recording", "occasion_mean"):
            queries = (tuple((j,) for group in future for j in group)
                       if target == "recording" else tuple(future))
            key = (experiment, cohort, k, allocation, target)
            cases[key].append(Case(person, tuple(baseline), queries))

    maximum = 4 if dataset == "ldh" else 3
    for _, unit in rows.groupby(["participant", "unit"], sort=True):
        person = unit.participant.iloc[0]
        all_visits = [(v, tuple(g.index[valid[g.index]])) for v, g in unit.groupby("visit", sort=True)]
        first = all_visits[0][1]
        if dataset == "nhanes":
            first = next((ix for visit, ix in all_visits if visit == 1), ())
        future = [idx for v, idx in all_visits[1:] if idx and (dataset != "nhanes" or v == 2)]
        if dataset == "nhanes":
            future = [ix for visit, ix in all_visits if visit == 2 and ix]

        def eligible(count):
            if len(first) < count:
                return False
            return dataset != "nhanes" or rows.loc[list(first[:count]), "order"].tolist() == list(range(1, count+1))

        for k in range(1, maximum+1):
            if eligible(k):
                add(person, [first[:k]], future, "single", "all_eligible", str(k))
                if eligible(maximum):
                    add(person, [first[:k]], future, "single", f"common_k{maximum}", str(k))

        if dataset == "parkinson":
            options = {
                "k2": [(2,), (1, 1)],
                "k4": [(4,), (2, 2), (1, 1, 1, 1)],
                "k4_with_unbalanced": [(4,), (3, 1), (2, 2), (1, 1, 1, 1)],
            }
            for cohort, allocations in options.items():
                bases = [earliest_allocation(all_visits, a) for a in allocations]
                if any(base is None for base in bases):
                    continue
                cutoff = max(j for _, j in bases)
                queries = [ids for _, ids in all_visits[cutoff+1:] if ids]
                for a, (groups, _) in zip(allocations, bases):
                    add(person, groups, queries, "allocation", cohort, "+".join(map(str, a)))
    return {key: value for key, value in cases.items()
            if key[1] != "k4_with_unbalanced" or len(value) >= 20}


def training_arrays(rows, X, valid, people):
    mask = rows.participant.isin(people).to_numpy() & valid
    train = rows.loc[mask]
    scaler = StandardScaler().fit(X[mask])
    Z = scaler.transform(X)
    return Z, scaler.scale_, mask, train.unit.tolist(), train.visit.tolist()


def estimate(arm, arrays, eta, dataset):
    Z, _, mask, units, visits = arrays
    if arm in ("A", "B"):
        return prm.fit_ir(Z[mask], units, eta if arm == "B" else None)
    return prm.fit_visit(Z[mask], units, visits, eta if arm == "D" else None,
                         matrix_diagonal=(arm == "C" and dataset == "nhanes"))


def observations(Z, pars, case, model="personalized"):
    """Yield original Gaussian radii and determinants for targets of each size."""
    groups = [Z[list(indices)] for indices in case.groups]
    if all(len(target) == 1 for target in case.future):
        chunks = {1: Z[np.array(case.future).ravel()]}
    else:
        means = defaultdict(list)
        for target in case.future:
            means[len(target)].append(Z[list(target)].mean(0))
        chunks = {ell: np.stack(values) for ell, values in means.items()}
    for ell, y in chunks.items():
        m, S, V = prm.predict(groups, pars, ell, model=model)
        d, ld = prm.radial_score(y, m, S)
        yield d, ld, V


def validation_records(cases, val, arrays, par, dataset):
    Z, scales = arrays[:2]
    jacobian = np.log(scales).sum() if dataset == "nhanes" else 0.
    records = defaultdict(list)
    for case in cases:
        if case.person in val:
            for d, ld, _ in observations(Z, par, case):
                records[case.person].append(np.column_stack([d, np.full(len(d), ld+2*jacobian)]))
    if not records:
        raise ValueError("Each training validation fold needs eligible later targets")
    fold = [np.concatenate(q) for q in records.values()]
    weights = np.concatenate([np.full(len(q), 1/(4*len(fold)*len(q))) for q in fold])
    d, ld = np.concatenate(fold).T
    return d, ld, weights


def inner_fit(rows, X, valid, people, cases, dataset):
    if dataset == "nhanes":
        seed = hash_seed("20260909|inner|confirmation_final", 4)
        ids = sorted(people, key=int)
        arms = ("D",)
    else:
        seed, ids = 17, sorted(people)
        arms = "ABCD" if dataset == "ldh" else ("B", "D")
    ids = np.asarray(ids)
    folds = [(training_arrays(rows, X, valid, set(ids[tr])), set(ids[val]))
             for tr, val in KFold(4, shuffle=True, random_state=seed).split(ids)]
    selected, calibration = {}, {}
    for arm in arms:
        by_eta = {}
        # Matrix shape tuning precedes radial recalibration.
        for eta in prm.ETAS if arm in "BD" else (None,):
            values = [validation_records(cases, val, a, estimate(arm, a, eta, dataset), dataset)
                      for a, val in folds]
            by_eta[eta] = tuple(np.concatenate(x) for x in zip(*values))
        p = X.shape[1]

        def loss(eta):
            d, ld, w = by_eta[eta]
            return np.average(prm.nlpd(d, ld, p), weights=w)

        best = min(by_eta, key=loss)
        selected[arm] = best
        calibration[arm] = prm.recalibrate(*by_eta[best], p, gaussian_only=arm not in "BD")
    if dataset == "nhanes":
        calibration["IR_m"] = calibration["D"]
    return selected, calibration


def metric_names():
    return ["nlpd", "log_volume", "trace", *[f"cov{g:g}" for g in prm.LEVELS]]


def score_case(Z, par, case, center_jacobian, calibration, mode):
    p = Z.shape[1]
    shapes = {"G": (1., np.inf)}
    if calibration is not None:
        a, radial = calibration
        shapes["Gs"] = (a, np.inf)
        if radial is not None:
            shapes["R"] = radial
    samples = list(observations(Z, par, case, mode))
    for family, (a, nu) in shapes.items():
        sums = []
        cut = prm.cutoff(p, a=a, nu=nu)
        for d, ld, V in samples:
            loss = prm.nlpd(d, ld, p, a, nu) + center_jacobian/p
            volume = prm.log_volume(ld, p, cut[5]) + center_jacobian
            trace = np.trace(V) if V is not None else np.nan
            sums.append(np.column_stack([loss, np.full(len(d), volume), np.full(len(d), trace),
                                         d[:, None] <= cut]))
        yield family, np.concatenate(sums)


def evaluate(rows, features, folds, dataset):
    """Fit the grouped workflows, returning one aggregate vector per participant/arm/setting."""
    if rows[KEYS].isna().any().any() or rows.duplicated(KEYS).any():
        raise ValueError("Missing or duplicate acquisition keys")
    if rows.groupby("unit").participant.nunique().gt(1).any():
        raise ValueError("Each unit must belong to one participant")
    rows = rows.sort_values(KEYS, kind="stable").reset_index(drop=True)
    X = rows[features].to_numpy(dtype=float, copy=True)
    valid = np.isfinite(X).all(1)
    X[~valid] = np.nan
    designs = build_design(rows, valid, dataset)
    inner_cases = designs.get(("single", "all_eligible", 1, "1", "recording"))
    if not inner_cases:
        raise ValueError("No eligible individual acquisitions at later visits")
    out = []
    for fold in sorted(set(folds.values()) if dataset != "nhanes" else {1}):
        test = {person for person, f in folds.items() if f == fold}
        train = set(folds)-test
        eta, calibration = inner_fit(rows, X, valid, train, inner_cases, dataset)
        arrays = training_arrays(rows, X, valid, train)
        Z, scales = arrays[:2]
        arms = ("C", "D") if dataset == "nhanes" else "ABCD"
        fits = {arm: estimate(arm, arrays, eta.get(arm), dataset) for arm in arms}
        fits.update(IR_m=prm.matched_ir(fits["D"]), population=fits["D"], unshrunk=fits["D"])
        if dataset == "nhanes":
            fits["matched_diagonal"] = {name: np.diag(np.diag(a)) if name != "mu" else a
                                       for name, a in fits["D"].items()}
        jacobian = np.log(scales).sum() if dataset == "nhanes" else 0.
        for key, cases in designs.items():
            aggregate = defaultdict(list)
            for case in cases:
                if case.person not in test:
                    continue
                for arm, par in fits.items():
                    mode = arm if arm in ("population", "unshrunk") else "personalized"
                    cal = calibration.get(arm)
                    if cal is not None and arm in "AC":
                        cal = (cal[0], None)
                    for family, values in score_case(Z, par, case, jacobian, cal, mode):
                        aggregate[case.person, arm, family].append(values)
            for (person, arm, family), values in aggregate.items():
                data = np.concatenate(values)
                out.append((*key, person, arm, family, len(data), *data.mean(0)))
    cols = ["experiment", "cohort", "k", "allocation", "target", "participant",
            "model", "family", "queries", *metric_names()]
    return pd.DataFrame(out, columns=cols)


def subset(scores, k, allocation, target, cohort="all_eligible", experiment="single"):
    return scores.loc[(scores.experiment == experiment) & (scores.cohort == cohort)
                      & (scores.k == k) & (scores.allocation == allocation)
                      & (scores.target == target)]


def paired_bootstrap(delta, draws, rng):
    n = len(delta)
    indices = rng.integers(n, size=(draws, n))
    return np.quantile(delta[indices].mean(1), [.025, .975])


def nhanes_table1_intervals(scores):
    """Retain the archived selection order of comparisons and metrics in the RNG stream."""
    rng = np.random.default_rng(20260910)
    by_setting = {}
    metrics = ["nlpd", "cov0.9", "cov0.95", "log_volume"]
    comparisons = [("D", "IR_m"), ("D", "C"), ("D", "matched_diagonal"), ("D", "unshrunk")]
    for k in (1, 2, 3):
        for target in ("occasion_mean", "recording"):
            d = subset(scores, k, str(k), target).query("family == 'G'")
            for high, low in comparisons:
                a = d[d.model.eq(high)].sort_values("participant", key=lambda s: s.astype(int))
                b = d[d.model.eq(low)].sort_values("participant", key=lambda s: s.astype(int))
                if a.participant.tolist() != b.participant.tolist():
                    raise ValueError("Unpaired NHANES model comparison")
                for metric in metrics:
                    diff = a[metric].to_numpy() - b[metric].to_numpy()
                    draws = rng.choice(diff, size=(1000, len(diff)), replace=True)
                    if (high, low, metric) == ("D", "IR_m", "nlpd"):
                        by_setting[k, target] = np.quantile(draws.mean(1), [.025, .975])
    return by_setting


def table1(scores, dataset, panel, p):
    later, mean = "recording", "occasion_mean"
    if dataset == "parkinson":
        designs = [(1, "1", later, "B", "A", "all_eligible", "single"),
                   (1, "1", later, "D", "C", "all_eligible", "single"),
                   (4, "2+2", mean, "D", "IR_m", "k4", "allocation")]
    elif dataset == "nhanes":
        designs = [(1, "1", later, "D", "IR_m", "all_eligible", "single"),
                   (3, "3", mean, "D", "IR_m", "all_eligible", "single")]
        nh_intervals = nhanes_table1_intervals(scores)
    else:
        designs = [(4, "4", later, "B", "A", "all_eligible", "single"),
                   (4, "4", later, "D", "C", "all_eligible", "single"),
                   (4, "4", later, "D", "B", "all_eligible", "single"),
                   (4, "4", mean, "D", "B", "all_eligible", "single")]
    results = []
    for k, allocation, target, high, low, cohort, experiment in designs:
        d = subset(scores, k, allocation, target, cohort, experiment).query("family == 'G'")
        if d.empty and dataset == "ldh":
            continue
        def ordered(arm):
            rows = d[d.model.eq(arm)]
            return rows.sort_values("participant", key=(lambda s: s.astype(int)) if dataset != "ldh" else None)

        a, b = ordered(high), ordered(low)
        ids = tuple(a.participant)
        if ids != tuple(b.participant) or not ids or not np.array_equal(a.queries, b.queries):
            raise ValueError("Unpaired or empty model comparison")
        delta = a.nlpd.to_numpy()-b.nlpd.to_numpy()
        if dataset == "nhanes":
            ci = nh_intervals[k, target]
        else:
            if dataset == "parkinson":
                key = (experiment, cohort, k, allocation, target, "all_followup")
                seed = hash_seed(repr((2026112501, key, tuple(map(int, ids)))))
            else:
                label = {("B", "A"): "Correlation_without_visits",
                         ("D", "C"): "Correlation_with_visits",
                         ("D", "B"): "Visits_correlated"}[high, low]
                code = "later_visit" if target == later else "later_visit_mean"
                seed = hash_seed(str((20261109, (panel, cohort, code, k, label))))
            ci = paired_bootstrap(delta, 5000, np.random.default_rng(seed))
        results.append(dict(k=k, allocation=allocation, target=target, old=low, new=high,
                            participants=len(a), queries=int(a.queries.sum()), delta_nlpd=delta.mean(),
                            lower=ci[0], upper=ci[1], coverage_old=b["cov0.95"].mean(),
                            coverage_new=a["cov0.95"].mean(),
                            volume_ratio_root=np.exp((a.log_volume.to_numpy()-b.log_volume.to_numpy()).mean()/p)))
    return pd.DataFrame(results)


def table2(scores):
    results = []
    for cohort, layouts in [("k2", ["2", "1+1"]), ("k4_with_unbalanced", ["4", "3+1", "2+2", "1+1+1+1"])]:
        for allocation in layouts:
            k = sum(map(int, allocation.split("+")))
            for target in ("recording", "occasion_mean"):
                d = subset(scores, k, allocation, target, cohort, "allocation").query("model == 'D' and family == 'G'")
                if d.empty:
                    continue
                results.append(dict(allocation=allocation, target=target, trace=d.trace.mean(),
                                    nlpd=d.nlpd.mean(), coverage=d["cov0.95"].mean()))
    return pd.DataFrame(results)


def table3(scores):
    d = subset(scores, 1, "1", "recording").query("model == 'D'")
    output = []
    for family in ("G", "Gs", "R"):
        g = d[d.family.eq(family)]
        level_coverage = g[[f"cov{x:g}" for x in prm.LEVELS]].mean().to_numpy()
        output.append(dict(family=family, participants=len(g), queries=int(g.queries.sum()),
                           nlpd=g.nlpd.mean(), calibration_error=prm.calibration_error(level_coverage),
                           coverage50=level_coverage[0], coverage95=level_coverage[5]))
    return pd.DataFrame(output)


def summarize(scores):
    """Participant-balanced metrics for all eligible k, allocations and targets."""
    keys = ["experiment", "cohort", "k", "allocation", "target", "model", "family"]
    groups = scores.groupby(keys, sort=True)
    means = groups[metric_names()].mean()
    means["participants"] = groups.size()
    means["queries"] = groups.queries.sum()
    means["calibration_error"] = prm.calibration_error(
        means[[f"cov{x:g}" for x in prm.LEVELS]].to_numpy())
    return means.reset_index()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=["ldh", "parkinson", "nhanes"])
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--features", nargs="+", help="LDH or generic biomarker columns")
    parser.add_argument("--folds", type=Path, help="optional LDH participant/fold CSV")
    args = parser.parse_args()
    if args.out.resolve().is_relative_to(Path(__file__).resolve().parent):
        parser.error("write generated results outside the source folder")
    if args.dataset == "parkinson":
        rows, features, folds = load_parkinson(args.input)
    elif args.dataset == "nhanes":
        rows, features, folds = load_nhanes(args.input)
    else:
        rows, features, folds = load_ldh(args.input, args.features, args.folds)
    panel = "compact12" if len(features) == 12 else "full90"
    with threadpool_limits(limits=1):
        scores = evaluate(rows, features, folds, args.dataset)
        outputs = {"table1": table1(scores, args.dataset, panel, len(features)),
                   "table3": table3(scores), "summary": summarize(scores)}
        if args.dataset == "parkinson":
            outputs["table2"] = table2(scores)
    args.out.mkdir(parents=True, exist_ok=True)
    for name, output in outputs.items():
        output.to_csv(args.out/f"{name}.csv", index=False)
        if name != "summary":
            print(f"{name}\n{output.to_string(index=False)}\n")


if __name__ == "__main__":
    main()
