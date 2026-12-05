"""Re-evaluate the retained paper tables using mean seed metrics on shared draws."""

import csv
from dataclasses import dataclass

import numpy as np

import paper_tables as paper


DRAWS = 20_000
BOOTSTRAP_SEED = 42
SEEDS = tuple(sorted(paper.SEEDS))
METRICS = ('accuracy', 'balanced_accuracy', 'auroc', 'auprc', 'precision_0', 'precision_1',
           'precision_macro', 'recall_0', 'recall_1', 'recall_macro', 'f1_0', 'f1_1', 'f1_macro')
BA = METRICS.index('balanced_accuracy')
LEVELS = ('recording', 'participant')
DURATIONS = ('15s', '20s', '30s')


@dataclass(frozen=True)
class Arm:
    model: tuple
    comparison: str
    subset: str = 'full'
    version: str = 'full'


def divide(numerator, denominator):
    return np.divide(numerator, denominator, out=np.zeros_like(numerator, dtype=float),
                     where=denominator != 0)


def weighted_metrics(labels, probability, weights, owner):
    """Score the complete test set and each weighted bootstrap draw."""
    positive = labels == 1
    predicted = probability > .5
    counts = np.zeros((weights.shape[1], 4))
    np.add.at(counts, owner, np.column_stack((~positive & ~predicted, ~positive & predicted,
                                             positive & ~predicted, positive & predicted)))
    tn, fp, fn, tp = (weights @ counts).T
    recall_0 = tn / (tn + fp)
    recall_1 = tp / (tp + fn)
    ba = (recall_0 + recall_1) * .5
    precision_0 = divide(tn, tn + fn)
    precision_1 = divide(tp, tp + fp)
    f1_0 = 2 * tn / (2 * tn + fp + fn)
    f1_1 = 2 * tp / (2 * tp + fp + fn)
    accuracy = (tp + tn) / (tp + tn + fp + fn)

    order = np.argsort(-probability, kind='stable')
    boundaries = np.r_[0, np.flatnonzero(np.diff(probability[order])) + 1]
    sorted_owner = owner[order]
    sorted_positive = positive[order]
    auc = np.empty(len(weights))
    ap = np.empty(len(weights))
    for start in range(0, len(weights), 512):
        batch = slice(start, start + 512)
        recording_weights = weights[batch, sorted_owner]
        pos = np.add.reduceat(recording_weights * sorted_positive, boundaries, axis=1, dtype=np.int32)
        neg = np.add.reduceat(recording_weights * ~sorted_positive, boundaries, axis=1, dtype=np.int32)
        cum_pos = pos.cumsum(1, dtype=np.int32)
        cum_neg = neg.cumsum(1, dtype=np.int32)
        precision = divide(cum_pos, cum_pos + cum_neg)
        ap[batch] = (precision * pos).sum(1) / cum_pos[:, -1]
        auc[batch] = (neg * (cum_pos - .5 * pos)).sum(1) / (cum_pos[:, -1] * cum_neg[:, -1])
    return np.column_stack((accuracy, ba, auc, ap, precision_0, precision_1,
                            (precision_0 + precision_1) * .5, recall_0, recall_1, ba,
                            f1_0, f1_1, (f1_0 + f1_1) * .5))


def interval(scores, tail=.025):
    lower, upper = np.quantile(scores[1:], (tail, 1 - tail), axis=0)
    return scores[0], lower, upper, upper - lower


def score_cohort(condition, arms, pairs_path, metrics, ba_draws, expected=None):
    first = arms[0]
    population = paper.seed_predictions(first.model, first.subset, first.version)[first.comparison]
    subjects, owner, folds, labels, _ = paper.arrange([population])
    keys = sorted(population)
    size = len(keys), len(subjects)
    if set(folds) != set(range(1, 6)) or (expected is not None and size != expected):
        raise ValueError(f'Unexpected five-fold cohort size for {condition}: {size}')
    weights = paper.bootstrap_weights(subjects, folds, labels, draws=DRAWS, seed=BOOTSTRAP_SEED,
                                      pairs_path=pairs_path)
    recording_counts = np.bincount(owner)
    for arm in arms:
        display, _, family, _ = arm.model
        data = paper.seed_predictions(arm.model, arm.subset, arm.version)[arm.comparison]
        if set(data) != set(population):
            raise ValueError(f'Inconsistent test recordings or labels for {condition}, {display}')
        rec = np.array([[data[key][seed] for seed in SEEDS] for key in keys])
        part = np.zeros((len(subjects), len(SEEDS)))
        np.add.at(part, owner, rec)
        part /= recording_counts[:, None]
        for level, probability, truth, cluster in (
            ('recording', rec, labels[owner], owner),
            ('participant', part, labels, np.arange(len(subjects))),
        ):
            scores = [weighted_metrics(truth, p, weights, cluster) for p in probability.T]
            mean_scores = np.mean(scores, axis=0)
            ba_draws[arm, level] = mean_scores[:, BA].copy()
            point, low, high, width = interval(mean_scores)
            for i, name in enumerate(METRICS):
                row = dict(condition=condition, comparison=arm.comparison, version=arm.version,
                           training_subset=arm.subset, family=family, model=display, level=level,
                           metric=name, n_recordings=size[0], n_participants=size[1],
                           seed_mean_estimate=point[i], seed_mean_ci_lower=low[i], seed_mean_ci_upper=high[i],
                           seed_mean_ci_width=width[i])
                row.update({f'seed_{seed}_estimate': values[0, i] for seed, values in zip(SEEDS, scores, strict=True)})
                metrics.append(row)
        print(f'{condition}: {display}', flush=True)
    paper.seed_predictions.cache_clear()


def write_csv(destination, records, columns=None):
    with destination.open('w', encoding='utf-8', newline='') as stream:
        if columns is None:
            columns = list(records[0])
            writer = csv.DictWriter(stream, fieldnames=columns)
            writer.writeheader()
            writer.writerows(records)
        else:
            writer = csv.writer(stream)
            writer.writerow(columns)
            writer.writerows(records)


def format_ci(point, lower, upper):
    return f'{point:.3f} [{lower:.3f}, {upper:.3f}]'


def paired_results(contrasts, draws):
    results = []
    for condition, pairs, adjustment in contrasts:
        for level in LEVELS:
            for first, second in pairs:
                record = {'condition': condition, 'level': level, 'model_a': first.model[0],
                          'comparison_a': first.comparison, 'version_a': first.version,
                          'model_b': second.model[0], 'comparison_b': second.comparison,
                          'version_b': second.version, 'bonferroni_comparisons': adjustment}
                diffs = draws[first, level] - draws[second, level]
                point, lower, upper, width = interval(diffs)
                _, adjusted_low, adjusted_high, _ = interval(diffs, .025 / adjustment)
                record.update(seed_mean_difference=point, seed_mean_ci_lower=lower, seed_mean_ci_upper=upper,
                              seed_mean_ci_width=width, seed_mean_adjusted_ci_lower=adjusted_low,
                              seed_mean_adjusted_ci_upper=adjusted_high)
                results.append(record)
    return results
