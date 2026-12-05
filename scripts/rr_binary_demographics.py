"""Fit the paper's participant-level age and sex baseline."""

import json

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from rr_binary_classical import SEEDS, evaluation, labels, metrics, split_rows
from rr_binary_features import PROCESSED, ROOT, cohort, rows, write_rows


def estimator(c, seed):
    age = ColumnTransformer([('age', SimpleImputer(strategy='median', add_indicator=True), [0])],
                            remainder='passthrough')
    return make_pipeline(age, StandardScaler(), LogisticRegression(C=c, random_state=seed))


def main():
    participants = {r['subject']: r for r in rows(cohort('full') / 'participants.csv')}
    sex = {r['subject']: {'m': 0, 'f': 1}[r['sex']] for r in rows(PROCESSED / 'participant_sex.csv')}
    features = {s: [float(r['age_years']) if r['age_years'] else np.nan, sex[s]] for s, r in participants.items()}
    for subset in ('full', 'matched'):
        for fold in range(1, 6):
            split = split_rows('full', fold, subset)
            train, val = (list({r['subject']: r for r in split[role]}.values()) for role in ('train', 'val'))
            x_train, x_val = ([features[r['subject']] for r in group] for group in (train, val))
            y_train, y_val = labels(train), labels(val)
            candidates = []
            for c in (.1, 1, 10):
                fitted = estimator(c, SEEDS[0]).fit(x_train, y_train)
                candidates.append(dict(C=c, **metrics(y_val, fitted.predict_proba(x_val)[:, 1])))
            chosen = max(candidates, key=lambda x: (x['balanced_accuracy'], x['auroc']))
            views = {'full_to_full' if subset == 'full' else 'matched_to_matched': split['test']}
            if subset == 'full':
                views['full_to_matched'] = [r for r in split['test'] if r['matched_subset'] == 'True']
            predictions, detail = [], []
            for seed in SEEDS:
                fitted = estimator(chosen['C'], seed).fit(x_train + x_val, np.concatenate((y_train, y_val)))
                for comparison, records in views.items():
                    probabilities = fitted.predict_proba([features[r['subject']] for r in records])[:, 1]
                    tags = dict(version='full', subset=subset, feature_set='metadata', family='metadata',
                                validation_winner=True, fold=fold, seed=seed, comparison=comparison)
                    pred, scores = evaluation(records, probabilities, **tags)
                    predictions.extend(pred)
                    detail.extend(scores)
            path = ROOT / f'outputs/demographic/classical/full/{subset}/metadata/fold_{fold}'
            write_rows(path / 'predictions.csv', predictions)
            write_rows(path / 'metrics.csv', detail)
            write_rows(path / 'validation_search.csv', candidates)
            (path / 'complete.json').write_text(json.dumps({'C': chosen['C']}) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
