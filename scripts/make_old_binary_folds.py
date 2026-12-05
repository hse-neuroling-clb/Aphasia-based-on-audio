"""Construct participant-disjoint binary aphasia folds and demographic matches."""
from __future__ import annotations

import argparse
import collections
import csv
from datetime import datetime
import hashlib
import json
from pathlib import Path
import sys
import wave

import numpy as np
from openpyxl import load_workbook
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix, csr_matrix, vstack

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.prepare_alternative_severity import DEFAULT_WORKBOOK, PATIENT_SHEET

ROTATIONS = (
    ("train", "train", "train", "val", "test"),
    ("test", "train", "train", "train", "val"),
    ("val", "test", "train", "train", "train"),
    ("train", "val", "test", "train", "train"),
    ("train", "train", "val", "test", "train"),
)
BALANCE_BUDGETS = {1: 1e-5, 2: .05, 3: .25, 5: .05, 6: .05, 7: 0}
# Later benchmarks of the original 30-second stage limit on the study machine
# found different partitions in 24/24 runs (100%) with up to eight concurrent
# replays and 0/6 runs (0%) when run one at a time. The fixed --stage-node-limits
# were added to reproduce the historical split independently of wall-clock timing.
DEFAULT_STAGE_NODE_LIMITS = (3500, 5900, 2017, 300, 300, 300)


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path, rows, fields=None):
    with Path(path).open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def number(value):
    try:
        n = float(value)
        return n if np.isfinite(n) else None
    except (ValueError, TypeError):
        return None


def sex(value):
    return {"m": "m", "f": "f", "м": "m", "ж": "f"}.get(str(value).strip().lower(), "")


def date(value):
    if isinstance(value, datetime):
        return value
    for fmt in ("%Y-%m-%d", "%d.%m.%Y"):
        try:
            return datetime.strptime(str(value), fmt)
        except ValueError:
            pass
    return None


def noise_floor(path):
    """10th percentile of 20 ms RMS dBFS, a pause/noise-floor proxy, not SNR."""
    with wave.open(str(path), "rb") as audio:
        if (audio.getnchannels(), audio.getsampwidth(), audio.getframerate()) != (1, 2, 16000):
            raise ValueError(f"Unsupported WAV: {path}")
        signal = np.frombuffer(audio.readframes(audio.getnframes()), dtype="<i2").astype(np.float64) / 32768
    frames = signal[:len(signal) // 320 * 320].reshape(-1, 320)
    rms = np.sqrt(np.mean(frames ** 2, axis=1))
    return float(20 * np.log10(max(float(np.quantile(rms, .10)), 1 / 32768)))


def recording_summary(recordings):
    duration = [r["duration_seconds"] for r in recordings]
    return dict(n_recordings=len(recordings), mean_duration_seconds=float(np.mean(duration)),
                total_duration_seconds=sum(duration),
                mean_noise_floor_proxy_dbfs=float(np.mean([r["noise_floor_proxy_dbfs"] for r in recordings])))


def load_participants(input_root):
    old = read_csv(input_root / "OLD/PROCESSED/all_audio.csv")
    metadata = {r["audio_stem"]: r for r in read_csv(input_root / "data/codings/new_coding_v2/severity/metadata.csv")}
    workbook = load_workbook(input_root / DEFAULT_WORKBOOK.relative_to(ROOT), read_only=True, data_only=True)
    try:
        revised_rows = {str(i): r for i, r in enumerate(workbook[PATIENT_SHEET].values, 1) if i > 1 and r[0] is not None}
    finally:
        workbook.close()
    by_subject = collections.defaultdict(list)
    recordings = []
    for r in old:
        m = metadata[Path(r["file_name"]).stem]
        if m["target_v2_aphasia_presence"] and m["target_v2_aphasia_presence"] != r["label"]:
            raise ValueError(f"Input still contains a confirmed incorrect label: {r['file_name']}")
        wav = input_root / "data/processed" / m["audio"]
        item = dict(r, subject=m["subject"], audio=wav.relative_to(input_root).as_posix(),
                    duration_seconds=float(m["duration_seconds"]), noise_floor_proxy_dbfs=noise_floor(wav),
                    diagnosis_verified=bool(m["target_v2_aphasia_presence"]))
        recordings.append(item)
        by_subject[m["subject"]].append((item, m))
    participants = []
    for subject, items in sorted(by_subject.items()):
        labels = {r["label"] for r, m in items}
        if len(labels) != 1:
            raise ValueError(f"Conflicting participant labels: {subject}")
        m = items[0][1]
        age, gender, age_source, sex_source = None, "", "", ""
        if subject.startswith("A-"):
            row_number = m["severity_v2_source_row"]
            patient = revised_rows.get(row_number)
            if patient:
                age, gender = number(patient[2]), sex(patient[3])
                age_source = sex_source = f"{PATIENT_SHEET}!row {row_number}"
            if age is None:
                age = number(m["aphasia_age_years"])
                age_source = "original_workbook_age" if age is not None else "missing"
            if not gender:
                gender = sex(m["aphasia_sex"])
                sex_source = "original_workbook_sex" if gender else "missing_or_invalid"
        else:
            gender = sex(m["norm_sex"])
            sex_source = "normal_workbook_sex" if gender else "missing_or_invalid"
            birthday, recording_date = date(m["norm_date_of_birth"]), date(m["norm_rat_date"])
            if birthday and recording_date:
                age = (recording_date - birthday).days / 365.25
                age_source = "normal_exact_birth_and_recording_dates"
            else:
                age_source = "missing_incomplete_or_invalid_birth_date"
        if age is not None and not 18 <= age <= 110:
            raise ValueError(f"Implausible age {age}: {subject}")
        participants.append(dict(
            subject=subject, label=int(next(iter(labels))), sex=gender, age_years=age,
            age_source=age_source, sex_source=sex_source,
            diagnosis_verified=all(r["diagnosis_verified"] for r, m in items),
            healthy_control=subject.startswith("N-"),
            **recording_summary([r for r, _ in items]),
            matched_subset=False, pair_id="", base_fold=0,
        ))
    return participants, recordings


def optimal_matching(participants):
    """Two exact MILPs: maximum cardinality, then minimum total age distance."""
    controls = [p for p in participants if p["healthy_control"] and p["sex"] and p["age_years"] is not None]
    cases = [p for p in participants if p["label"] == 1 and p["diagnosis_verified"] and p["sex"] and p["age_years"] is not None]
    edges = [(i, j, abs(c["age_years"] - a["age_years"])) for i, c in enumerate(controls)
             for j, a in enumerate(cases) if c["sex"] == a["sex"] and abs(c["age_years"] - a["age_years"]) <= 5]
    if not edges:
        return [], {"cardinality": 0, "eligible_controls": len(controls), "eligible_cases": len(cases)}
    incidence = coo_matrix((np.ones(2 * len(edges)),
                           ([i for i, j, d in edges] + [len(controls) + j for i, j, d in edges], list(range(len(edges))) * 2)),
                          shape=(len(controls) + len(cases), len(edges))).tocsr()
    constraints = [LinearConstraint(incidence, 0, 1)]
    first = milp(-np.ones(len(edges)), integrality=np.ones(len(edges)), bounds=Bounds(0, 1), constraints=constraints,
                 options={"mip_rel_gap": 0})
    if not first.success:
        raise RuntimeError(f"Matching cardinality not solved optimally: {first.message}")
    count = int(round(first.x.sum()))
    constraints.append(LinearConstraint(np.ones((1, len(edges))), count, count))
    second = milp(np.array([d for i, j, d in edges]), integrality=np.ones(len(edges)), bounds=Bounds(0, 1),
                  constraints=constraints, options={"mip_rel_gap": 0})
    if not second.success:
        raise RuntimeError(f"Matching distance not solved optimally: {second.message}")
    selected = sorted([e for e, x in zip(edges, second.x) if x > .5], key=lambda e: controls[e[0]]["subject"])
    pairs = []
    for n, (i, j, distance) in enumerate(selected, 1):
        c, a = controls[i], cases[j]
        pair_id = f"pair_{n:03d}"
        for p in (c, a):
            p.update(matched_subset=True, pair_id=pair_id)
        pairs.append(dict(pair_id=pair_id, control_subject=c["subject"], aphasia_subject=a["subject"], sex=c["sex"],
                          control_age=c["age_years"], aphasia_age=a["age_years"], age_difference_years=distance))
    return pairs, dict(cardinality=count, eligible_controls=len(controls), eligible_cases=len(cases),
                       total_age_difference_years=sum(p["age_difference_years"] for p in pairs),
                       mean_age_difference_years=float(np.mean([p["age_difference_years"] for p in pairs])),
                       maximum_age_difference_years=max(p["age_difference_years"] for p in pairs),
                       solver="scipy.optimize.milp / HiGHS; both passes optimal (zero requested relative gap)")


def balance_features(participants):
    """Additive residuals: each class separately, with participant weighting."""
    features, priorities = [], []
    labels = np.array([p["label"] for p in participants])
    for label in (0, 1):
        mask = labels == label
        n = mask.sum()

        def add(values, priority, center=True):
            v = np.array(values, dtype=float)
            if center:
                v = v - np.mean(v[mask])
            scale = max(float(np.std(v[mask])), 1e-9) * n / 5
            if np.ptp(v[mask]) > 1e-8:
                features.append(np.where(mask, v, 0) / scale)
                priorities.append(priority)

        add([p["n_recordings"] for p in participants], 1)
        add([p["sex"] == "f" for p in participants], 2)
        add([bool(p["sex"]) for p in participants], 2)
        known_age = [p["age_years"] for p in participants if p["label"] == label and p["age_years"] is not None]
        mean_age = np.mean(known_age)
        add([p["age_years"] if p["age_years"] is not None else mean_age for p in participants], 3)
        add([p["age_years"] is not None for p in participants], 3)
        add([(p["age_years"] - mean_age) ** 2 if p["age_years"] is not None else 0 for p in participants], 3)
        for count in (1, 2, 3, 4):
            add([min(p["n_recordings"], 4) == count for p in participants], 5)
        add([p["mean_duration_seconds"] for p in participants], 6)
        add([p["mean_noise_floor_proxy_dbfs"] for p in participants], 7)
    matched = np.array([p["matched_subset"] for p in participants])
    for values, priority in (([p["sex"] == "f" for p in participants], 2),
                             ([p["age_years"] or 0 for p in participants], 3)):
        v = np.asarray(values, dtype=float)
        if matched.any() and np.std(v[matched]) > 0:
            features.append(np.where(matched, v - v[matched].mean(), 0) / (np.std(v[matched]) * matched.sum() / 5))
            priorities.append(priority)
    return np.array(features).T, priorities


def assign_folds(participants, pairs, seed, time_limit=None, *, node_limits=DEFAULT_STAGE_NODE_LIMITS):
    """Sequential L1 optimization, preserving achieved higher-priority scores.

    Target subject quotas, total participants and matched-pair counts differ by
    at most one across folds. Other criteria are optimized in task priority order.
    Limited stages report gaps and keep a previous feasible solution if needed.
    """
    units = collections.defaultdict(list)
    for i, p in enumerate(participants):
        units[p["pair_id"] or p["subject"]].append(i)
    groups = list(units.values())
    rng = np.random.default_rng(seed)
    rng.shuffle(groups)
    n = len(groups)
    features, priorities = balance_features(participants)
    unit_features = np.array([features[g].sum(axis=0) for g in groups])
    d = features.shape[1]
    binary_count, slack_count = n * 5, d * 5
    variable_count = binary_count + slack_count
    matrices, lows, highs = [], [], []

    def constraint(coeff, low, high):
        matrices.append(csr_matrix(coeff))
        lows.extend(np.broadcast_to(low, coeff.shape[0]))
        highs.extend(np.broadcast_to(high, coeff.shape[0]))

    once = np.zeros((n, variable_count))
    for i in range(n):
        once[i, i * 5:i * 5 + 5] = 1
    constraint(once, 1, 1)
    for label in (0, 1):
        total = sum(p["label"] == label for p in participants)
        counts = np.array([sum(participants[i]["label"] == label for i in g) for g in groups])
        a = np.zeros((5, variable_count))
        for f in range(5):
            a[f, f:binary_count:5] = counts
        constraint(a, total // 5, (total + 4) // 5)
    for counts, total in ((np.array([len(g) for g in groups]), len(participants)),
                          (np.array([len(g) == 2 for g in groups]), len(pairs))):
        a = np.zeros((5, variable_count))
        for f in range(5):
            a[f, f:binary_count:5] = counts
        constraint(a, total // 5, (total + 4) // 5)
    residual = np.zeros((slack_count, variable_count))
    for j in range(d):
        for f in range(5):
            residual[j * 5 + f, f:binary_count:5] = unit_features[:, j]
    positive, negative = residual.copy(), -residual
    positive[:, binary_count:] = -np.eye(slack_count)
    negative[:, binary_count:] = -np.eye(slack_count)
    constraint(positive, -np.inf, 0)
    constraint(negative, -np.inf, 0)
    lower = np.zeros(variable_count)
    upper = np.r_[np.ones(binary_count), np.full(slack_count, np.inf)]
    integral = np.r_[np.ones(binary_count), np.zeros(slack_count)]
    best, log, limits = None, [], {}
    levels = (1, 2, 3, 5, 6, 7)
    feature_masks = {level: np.array(priorities) == level for level in levels}
    buckets = collections.defaultdict(list)
    for i, g in enumerate(groups):
        buckets[tuple(sorted(participants[j]["label"] for j in g))].append(i)
    swappable = [np.array(bucket) for bucket in buckets.values() if len(bucket) > 1]
    for stage_index, priority in enumerate(levels):
        objective = np.zeros(variable_count)
        for j, level in enumerate(priorities):
            if level == priority:
                objective[binary_count + j * 5:binary_count + j * 5 + 5] = 1
        stop = {"time_limit": time_limit} if time_limit is not None else {"node_limit": node_limits[stage_index]}
        result = milp(objective, integrality=integral, bounds=Bounds(lower, upper),
                      constraints=LinearConstraint(vstack(matrices).tocsr(), np.array(lows), np.array(highs)),
                      options={**stop, "mip_rel_gap": 0.005})
        if result.x is not None:
            def actual_score(x):
                folds = x[:binary_count].reshape(n, 5).argmax(axis=1)
                return sum(float(np.abs(unit_features[folds == f][:, feature_masks[priority]].sum(axis=0)).sum()) for f in range(5))
            if best is None or actual_score(result.x) < actual_score(best):
                best = result.x
        elif best is None:
            raise RuntimeError(f"No feasible fold assignment: {result.message}")
        assignment = best[:binary_count].reshape(n, 5).argmax(axis=1)
        totals = np.array([unit_features[assignment == f].sum(axis=0) for f in range(5)])
        value = float(np.abs(totals[:, feature_masks[priority]]).sum())
        swaps = 0
        for _ in range(30000):
            bucket = swappable[int(rng.integers(len(swappable)))]
            a, b = rng.choice(bucket, 2, replace=False)
            fa, fb = assignment[a], assignment[b]
            if fa == fb:
                continue
            delta = unit_features[b] - unit_features[a]
            old = totals[[fa, fb]].copy()
            new = old + np.array([delta, -delta])
            abs_change = np.abs(new) - np.abs(old)
            improvement = float(abs_change[:, feature_masks[priority]].sum())
            if improvement >= -1e-10:
                continue
            valid = all(float(np.abs(totals[:, feature_masks[level]]).sum() + abs_change[:, feature_masks[level]].sum()) <= limit + 1e-8
                        for level, limit in limits.items())
            if valid:
                totals[[fa, fb]] = new
                assignment[a], assignment[b] = fb, fa
                value += improvement
                swaps += 1
        best = np.r_[np.eye(5)[assignment].reshape(-1), np.abs(totals).T.reshape(-1)]
        log.append(dict(priority=priority, objective=value, status=int(result.status),
                        **stop, mip_node_count=getattr(result, "mip_node_count", None),
                        message=result.message, relative_gap=float(result.mip_gap) if getattr(result, "mip_gap", None) is not None else None,
                        incumbent_returned=result.x is not None, local_refinement_swaps=swaps,
                        later_stage_budget=BALANCE_BUDGETS[priority]))
        limits[priority] = value + BALANCE_BUDGETS[priority]
        constraint(objective.reshape(1, -1), -np.inf, limits[priority] + 1e-8)
        print(f"Priority {priority}: objective {value:.6f}; {result.message}", flush=True)
    assignment = best[:binary_count].reshape(n, 5).argmax(axis=1)
    for group, fold in zip(groups, assignment):
        for i in group:
            participants[i]["base_fold"] = int(fold) + 1
    for entry in log:
        entry["final_assignment_objective"] = float(np.abs(totals[:, feature_masks[entry["priority"]]]).sum())
    return log


def mean_sd(values):
    values = [v for v in values if v is not None]
    return (float(np.mean(values)), float(np.std(values, ddof=1)) if len(values) > 1 else None) if values else (None, None)


def smd(a, b):
    a, b = np.array(a, float), np.array(b, float)
    if len(a) < 2 or len(b) < 2:
        return None
    sd = np.sqrt((np.var(a, ddof=1) + np.var(b, ddof=1)) / 2)
    return float((a.mean() - b.mean()) / sd) if sd > 0 else (0.0 if a.mean() == b.mean() else None)


def stats(participants, recordings, scope, subset, fold, role):
    output = []
    ids = {p["subject"] for p in participants}
    recordings = [r for r in recordings if r["subject"] in ids]
    for label in ("all", 0, 1):
        ps = [p for p in participants if label == "all" or p["label"] == label]
        rs = [r for r in recordings if label == "all" or int(r["label"]) == label]
        age, age_sd = mean_sd([p["age_years"] for p in ps])
        count, count_sd = mean_sd([p["n_recordings"] for p in ps])
        duration, duration_sd = mean_sd([r["duration_seconds"] for r in rs])
        known = sum(bool(p["sex"]) for p in ps)
        output.append(dict(scope=scope, subset=subset, fold=fold, role=role, label=label, participants=len(ps), recordings=len(rs),
                           female=sum(p["sex"] == "f" for p in ps), male=sum(p["sex"] == "m" for p in ps),
                           missing_sex=len(ps)-known, female_fraction_known=sum(p["sex"] == "f" for p in ps)/known if known else None,
                           age_known=sum(p["age_years"] is not None for p in ps), age_mean=age, age_sd=age_sd,
                           missing_age=sum(p["age_years"] is None for p in ps),
                           matched_pairs=len({p["pair_id"] for p in ps if p["pair_id"]}),
                           recordings_per_participant_mean=count, recordings_per_participant_sd=count_sd,
                           duration_recording_mean_seconds=duration, duration_recording_sd_seconds=duration_sd,
                           duration_participant_mean_seconds=mean_sd([p["mean_duration_seconds"] for p in ps])[0],
                           noise_floor_proxy_recording_mean_dbfs=mean_sd([r["noise_floor_proxy_dbfs"] for r in rs])[0],
                           noise_floor_proxy_participant_mean_dbfs=mean_sd([p["mean_noise_floor_proxy_dbfs"] for p in ps])[0],
                           unverified_diagnosis_participants=sum(not p["diagnosis_verified"] for p in ps)))
    return output


def validate(participants, recordings, pairs):
    assert len({r["file_name"] for r in recordings}) == len(recordings)
    by_subject = {p["subject"]: p for p in participants}
    used = set()
    for pair in pairs:
        c, a = (by_subject[pair[k]] for k in ("control_subject", "aphasia_subject"))
        assert c["subject"] not in used and a["subject"] not in used
        used.update((c["subject"], a["subject"]))
        assert c["label"] == 0 and a["label"] == 1 and c["healthy_control"]
        assert c["sex"] == a["sex"] and c["sex"] and pair["age_difference_years"] <= 5
        assert c["base_fold"] == a["base_fold"]
    for label in (0, 1):
        counts = [sum(p["base_fold"] == f and p["label"] == label for p in participants) for f in range(1, 6)]
        assert max(counts) - min(counts) <= 1
    for p in participants:
        roles = [rotation[p["base_fold"]-1] for rotation in ROTATIONS]
        assert collections.Counter(roles) == {"train": 3, "val": 1, "test": 1}
    assert all(p["base_fold"] in range(1, 6) for p in participants)


def validate_exported(input_root, output):
    """Independently read every delivered list and verify the CV protocol."""
    source = read_csv(input_root / "OLD/PROCESSED/all_audio.csv")
    expected = {r["file_name"]: r["label"] for r in source}
    excluded = {r["file_name"] for r in read_csv(input_root / "OLD/PROCESSED/mislabeled_dysarthria_only.csv")}
    participants = read_csv(output / "participants.csv")
    by_subject = {p["subject"]: p for p in participants}
    matched_subjects = {p["subject"] for p in participants if p["matched_subset"] == "True"}
    matched_names = {r["file_name"] for r in read_csv(output / "recordings.csv") if r["subject"] in matched_subjects}
    tests = collections.Counter()
    counts = []
    for run, rotation in enumerate(ROTATIONS, 1):
        for subset in ("full", "matched"):
            lists = {role: read_csv(output / f"fold_{run}" / subset / f"{role}.csv") for role in ("train", "val", "test")}
            all_rows = [r for rows in lists.values() for r in rows]
            names = [r["file_name"] for r in all_rows]
            assert len(names) == len(set(names))
            assert set(names) == (set(expected) if subset == "full" else matched_names)
            assert not set(names) & excluded
            subject_roles = collections.defaultdict(set)
            for role, rows in lists.items():
                for r in rows:
                    assert r["label"] == expected[r["file_name"]]
                    assert (input_root / r["audio"]).is_file()
                    assert r["split"] == role == rotation[int(r["base_fold"]) - 1]
                    assert r["base_fold"] == by_subject[r["subject"]]["base_fold"]
                    subject_roles[r["subject"]].add(role)
                    if role == "test":
                        tests[subset, r["file_name"]] += 1
                    if subset == "matched":
                        assert r["matched_subset"] == "True" and r["pair_id"]
                counts.append(dict(cv_fold=run, subset=subset, split=role, recordings=len(rows),
                                   participants=len({r["subject"] for r in rows})))
            assert all(len(roles) == 1 for roles in subject_roles.values())
            for pair in read_csv(output / "matched_pairs.csv"):
                assert subject_roles[pair["control_subject"]] == subject_roles[pair["aphasia_subject"]]
                assert len(subject_roles[pair["control_subject"]]) == 1
    assert all(tests["full", name] == 1 for name in expected)
    assert all(tests["matched", name] == 1 for name in matched_names)
    result = dict(status="passed", checked_csv_lists=30, input_recordings=len(expected),
                  matched_recordings=len(matched_names), excluded_recordings=len(excluded),
                  pair_isolation=True, participant_isolation=True, exact_input_coverage=True,
                  original_labels_preserved=True, every_recording_tested_once=True,
                  counts=counts,
                  assignment_sha256=hashlib.sha256((output / "participants.csv").read_bytes()).hexdigest())
    (output / "validation.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--seed", type=int, default=42)
    budget = parser.add_mutually_exclusive_group()
    budget.add_argument("--stage-time-limit", type=float,
                        help="Use the original timed solver mode (pass 30 for the historical budget)")
    budget.add_argument("--stage-node-limits", type=int, nargs=len(BALANCE_BUDGETS), metavar="NODES",
                        default=DEFAULT_STAGE_NODE_LIMITS,
                        help="HiGHS node caps for priorities 1, 2, 3, 5, 6, and 7 (default: %(default)s)")
    parser.add_argument("--input-root", type=Path, default=ROOT, help="Root containing the original study inputs")
    parser.add_argument("--output", type=Path, help="Output directory for the fold files")
    args = parser.parse_args()
    input_root = args.input_root.resolve()
    output = args.output or input_root / "OLD/PROCESSED/FOLDS"
    if any(limit < 0 for limit in args.stage_node_limits):
        parser.error("--stage-node-limits requires nonnegative integers")
    if output.exists() and any(output.iterdir()):
        parser.error("Fold generation requires a new or empty output directory")
    output.mkdir(parents=True, exist_ok=True)
    participants, recordings = load_participants(input_root)
    pairs, matching = optimal_matching(participants)
    print(f"Loaded {len(recordings)} recordings / {len(participants)} participants; optimal matching: {len(pairs)} pairs", flush=True)
    solver_log = assign_folds(participants, pairs, args.seed, args.stage_time_limit,
                              node_limits=args.stage_node_limits)
    validate(participants, recordings, pairs)
    by_subject = {p["subject"]: p for p in participants}
    for r in recordings:
        p = by_subject[r["subject"]]
        r["old_split"] = r.pop("split")
        r.update(base_fold=p["base_fold"], matched_subset=p["matched_subset"], pair_id=p["pair_id"])
    for pair in pairs:
        pair["base_fold"] = by_subject[pair["control_subject"]]["base_fold"]
    write_csv(output / "participants.csv", participants)
    write_csv(output / "recordings.csv", recordings)
    write_csv(output / "matched_pairs.csv", pairs, ["pair_id", "control_subject", "aphasia_subject", "sex", "control_age", "aphasia_age", "age_difference_years", "base_fold"])
    statistics = []
    for subset in ("full", "matched"):
        ps = [p for p in participants if subset == "full" or p["matched_subset"]]
        statistics.extend(stats(ps, recordings, "overall", subset, "all", "all"))
        for f in range(1, 6):
            statistics.extend(stats([p for p in ps if p["base_fold"] == f], recordings, "base_fold", subset, f, "all"))
        for run, rotation in enumerate(ROTATIONS, 1):
            directory = output / f"fold_{run}" / subset
            directory.mkdir(parents=True, exist_ok=True)
            ids = {p["subject"] for p in ps}
            for role in ("train", "val", "test"):
                selected = [dict(r, split=role) for r in recordings if r["subject"] in ids and rotation[r["base_fold"]-1] == role]
                write_csv(directory / f"{role}.csv", selected)
                statistics.extend(stats([p for p in ps if rotation[p["base_fold"]-1] == role], recordings, "cv_rotation", subset, run, role))
    write_csv(output / "balance_statistics.csv", statistics)
    demographics = []
    for subset in ("before_matching", "after_matching"):
        ps = [p for p in participants if (p["healthy_control"] or (p["label"] == 1 and p["diagnosis_verified"]))
              and (subset == "before_matching" or p["matched_subset"])]
        a, c = ([p for p in ps if p["label"] == label] for label in (1, 0))
        for feature in ("age_years", "female"):
            av = [p["age_years"] for p in a if p["age_years"] is not None] if feature == "age_years" else [int(p["sex"] == "f") for p in a if p["sex"]]
            cv = [p["age_years"] for p in c if p["age_years"] is not None] if feature == "age_years" else [int(p["sex"] == "f") for p in c if p["sex"]]
            demographics.append(dict(subset=subset, feature=feature, aphasia_n=len(av), control_n=len(cv),
                                     aphasia_mean=mean_sd(av)[0], control_mean=mean_sd(cv)[0], smd_aphasia_minus_control=smd(av, cv)))
    write_csv(output / "matching_demographics.csv", demographics)
    exclusions = [dict(subject=p["subject"], label=p["label"], reason=(
        "nonhealthy_patient_control" if not p["healthy_control"] and p["label"] == 0 else
        "unverified_aphasia_diagnosis" if not p["diagnosis_verified"] else
        "missing_age_or_sex" if p["age_years"] is None or not p["sex"] else "no_optimal_match_within_caliper"))
        for p in participants if not p["matched_subset"]]
    write_csv(output / "unmatched_participants.csv", exclusions)
    hashes = {p.as_posix(): hashlib.sha256((input_root / p).read_bytes()).hexdigest() for p in (
        Path("OLD/PROCESSED/all_audio.csv"), Path("data/codings/new_coding_v2/severity/metadata.csv"),
        DEFAULT_WORKBOOK.relative_to(ROOT))}
    validation = validate_exported(input_root, output)
    manifest = dict(split_seed=args.seed, suggested_training_seeds=[42, 43, 44],
                    recordings=len(recordings), participants=len(participants), matching=matching,
                    rotations=ROTATIONS, input_sha256=hashes, balance_solver_stages=solver_log,
                    diagnosis_unverified_recordings=sum(not r["diagnosis_verified"] for r in recordings),
                    diagnosis_unverified_participants=sum(not p["diagnosis_verified"] for p in participants),
                    scipy_version=__import__("scipy").__version__, numpy_version=np.__version__, validation="passed",
                    exported_lists_validation="validation.json", assignment_sha256=validation["assignment_sha256"])
    (output / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    report = [
        "Five-fold binary aphasia cross-validation",
        f"Input: OLD/PROCESSED/all_audio.csv; {len(recordings)} recordings, {len(participants)} participants.",
        f"Matching: {len(pairs)} optimal non-reused pairs; same sex; <=5 years age difference.",
        "Matching first maximizes cardinality, then minimizes total absolute age difference (two exact MILPs).",
        "Only healthy N controls and verified aphasia diagnoses enter matching. Patient negatives and unverified diagnoses remain in full CV.",
        "Age: revised patient Age, fallback original Age; controls: days between full birth and RAT dates /365.25.",
        "Year-only, absent or malformed birth dates are not imputed.",
        "All unmatched participants remain in full CV. Same pair and all participant recordings remain in one base fold.",
        "Hard balance: class participant counts, total participants and pair counts differ by at most one across five groups.",
        "Other balance: sequential minimization of additive, standardized L1 residuals, separately by target class:",
        "1 recording counts; 2 sex balance and pair sex; 3 age mean/second moment/missing age and pair age;",
        "4 participant count already hard constrained; 5 recording-count distribution per participant; 6 mean duration; 7 noise-floor proxy.",
        "Centering removes class means; missing ages contribute zero age residual but age availability is balanced separately.",
        "MILP stages are refined with 30000 seeded pair/singleton swaps preserving hard quotas and earlier priority budgets.",
        f"Later-stage allowed increases in standardized L1 objectives: {BALANCE_BUDGETS}.",
        "These small budgets allow lower criteria to improve without freezing continuous age to numerical precision.",
        "Solver limits, gaps and achieved objectives are in manifest.json.",
        "Noise proxy: 10th percentile of 20 ms RMS in dBFS, floored at 1 PCM16 unit. Not calibrated background noise or true SNR.",
        f"Split seed: {args.seed}. Suggested training seeds: 42,43,44; no models trained in this task.",
        "fold_N identifies a CV rotation; base_fold identifies one of five disjoint participant groups.",
        "Rotations across base_fold 1..5:",
        *[f"  {i}: {','.join(rotation)}" for i, rotation in enumerate(ROTATIONS, 1)],
        "Each participant is train three times, validation once and test once. Old train/val/test membership is retained as provenance only.",
        "Full->Full uses fold_N/full/*.csv. Full->Matched evaluates full-trained models on fold_N/matched/test.csv.",
        "Matched->Matched can use fold_N/matched/{train,val,test}.csv; no decision to train that experiment is made here.",
        "balance_statistics.csv includes per-class and overall participant/recording counts, sex, age, recording count, duration and noise proxy.",
        "matching_demographics.csv reports before/after age and sex SMD, using pooled sample SD (positive = higher in aphasia).",
        "The before-matching comparison uses healthy controls and verified aphasia cases, with all available values for each feature.",
        "All 38 diagnosis-unverified recordings retain their old labels and are explicitly flagged; these 14 participants are not age/sex matched.",
        "Statistics weight participants equally for demographics. Both recording-weighted and participant-weighted duration/noise means are exported.",
        "Validation passed: input coverage, unique filenames, pair uniqueness/sex/caliper/isolation, subject class quotas, CV roles.",
        "The stage budgets in manifest.json record the solver settings for this export.",
    ]
    (output / "README.txt").write_text("\n".join(report) + "\n", encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
