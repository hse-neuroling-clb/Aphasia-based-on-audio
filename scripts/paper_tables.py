"""Paper model registry, out-of-fold predictions, and bootstrap strata."""

from collections import defaultdict
from functools import cache
from pathlib import Path
import csv

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'outputs/classical'
CHUNKS = ROOT / 'outputs/neural/final_block_and_scratch'
FINE = ROOT / 'outputs/neural/full_encoder'
WHOLE_ROOT = ROOT / 'outputs/whole_recordings/final_block_and_scratch'
FOLDS = ROOT / 'OLD/PROCESSED/FOLDS'
DRAWS = 20_000
SEEDS = {'42', '43', '44'}
CLASSICAL = (
    ('Prosody', BASE, 'classical', 'prosody'),
    ('All features', BASE, 'classical', 'all'),
    ('MFCC', BASE, 'classical', 'mfcc'),
    ('Spectral', BASE, 'classical', 'spectral'),
    ('Simple', BASE, 'classical', 'simple'),
    ('Chroma', BASE, 'classical', 'chroma'),
    ('Age and sex', ROOT / 'outputs/demographic', 'classical', 'metadata'),
)
NEURAL = (
    ('Wav2vec Base, full', FINE, 'deep', 'wav2vec2_base'),
    ('XLSR-53, full', FINE, 'deep', 'xlsr53'),
    ('CNN, log-mel', CHUNKS, 'deep', 'cnn_logmel'),
    ('CNN, MFCC', CHUNKS, 'deep', 'cnn_mfcc'),
    ('Wav2vec Base, final block', CHUNKS, 'deep', 'wav2vec2_base'),
    ('MobileNetV3-Large, log-mel', CHUNKS, 'deep', 'mobilenet_large_logmel'),
    ('MobileNetV3-Large, MFCC', CHUNKS, 'deep', 'mobilenet_large_mfcc'),
    ('SwishNet, log-mel', CHUNKS, 'deep', 'swishnet_logmel'),
    ('XLSR-53, final block', CHUNKS, 'deep', 'xlsr53'),
    ('SwishNet, MFCC', CHUNKS, 'deep', 'swishnet'),
)
WHOLE = (
    ('CNN, whole recording (log-mel)', WHOLE_ROOT, 'deep', 'cnn_recording_logmel'),
    ('SwishNet, whole recording (log-mel)', WHOLE_ROOT, 'deep', 'swishnet_recording_logmel'),
    ('MobileNetV3-Large, whole recording (log-mel)', WHOLE_ROOT, 'deep', 'mobilenet_large_recording_logmel'),
)


def rows(path):
    with path.open(encoding='utf-8-sig', newline='') as handle:
        yield from csv.DictReader(handle)


@cache
def seed_predictions(model, subset='full', version='full'):
    _, root, family, name = model
    if family == 'classical':
        folder = root / family / version / subset / name
        paths = sorted(folder.glob('fold_*/predictions.csv'))
        assert len(paths) == 5, folder
    elif family == 'chunk_flaml':
        paths = sorted(root.glob('fold_*/predictions.csv'))
        assert len(paths) == 5, root
    else:
        folder = root / family / subset / name
        paths = sorted(folder.glob('fold_*/*/predictions.csv'))
        assert len(paths) == 15, folder

    groups = defaultdict(lambda: defaultdict(dict))
    for path in paths:
        for row in rows(path):
            if row['level'] != 'recording' or (family == 'classical' and row['validation_winner'] != 'True'):
                continue
            key = (row['subject'], row['file_name'], int(row['fold']), int(row['label']))
            scores = groups[row['comparison']][key]
            assert row['seed'] not in scores, (path, key)
            scores[row['seed']] = float(row['probability_aphasia'])
    groups.pop('external_dysarthria_only', None)
    for comparison, data in groups.items():
        assert all(set(values) == SEEDS for values in data.values()), (folder, comparison)
    return groups


def arrange(items):
    keys = sorted(items[0])
    assert all(set(item) == set(keys) for item in items)
    subjects = sorted({record[0] for record in keys})
    index = {subject: i for i, subject in enumerate(subjects)}
    owner = np.array([index[record[0]] for record in keys])
    roles = {record[0]: record[2:] for record in keys}
    assert all(roles[record[0]] == record[2:] for record in keys)
    folds, labels = np.array([roles[s] for s in subjects]).T
    prob = np.array([[item[key] for item in items] for key in keys])
    return subjects, owner, folds, labels, prob


def bootstrap_weights(subjects, folds, labels, *, draws=DRAWS, seed=42, pairs_path=None):
    rng = np.random.default_rng(seed)
    weights = np.ones((draws + 1, len(subjects)), dtype=np.int16)
    if pairs_path is not None:
        index = {subject: i for i, subject in enumerate(subjects)}
        pairs = [(index[row['control_subject']], index[row['aphasia_subject']])
                 for row in rows(pairs_path)
                 if row['control_subject'] in index and row['aphasia_subject'] in index]
        assert sorted(np.array(pairs).ravel()) == list(range(len(subjects)))
        for fold in range(1, 6):
            cell = np.array([pair for pair in pairs if folds[pair[0]] == fold])
            assert len(cell) and (folds[cell] == fold).all()
            multiplicities = rng.multinomial(len(cell), np.full(len(cell), 1 / len(cell)), size=draws)
            for column in cell.T:
                weights[1:, column] = multiplicities
    else:
        for fold in range(1, 6):
            for label in (0, 1):
                cell = np.flatnonzero((folds == fold) & (labels == label))
                if len(cell):
                    weights[1:, cell] = rng.multinomial(len(cell), np.full(len(cell), 1 / len(cell)), size=draws)
    return weights
