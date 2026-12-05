"""Read the original paper's feature blocks and re-extract them from saved crops."""
from __future__ import annotations

import argparse
import csv
import io
import os
from pathlib import Path
import warnings
import zipfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / 'OLD/PROCESSED'
RESULTS = ROOT / 'outputs/binary_rr'
BLOCKS = ('mfcc', 'chroma', 'spectral', 'simple', 'zrc', 'prosody')
FEATURE_SETS = ('all', 'prosody', 'mfcc', 'chroma', 'spectral', 'simple')
LEGACY_WIDTHS = dict(zip(BLOCKS, (30784, 5772, 5291, 7, 481, 103)))
SIMPLE_NAMES = ('speech_samples', 'speech_intervals', 'mean_speech_samples', 'silence_samples',
                'silence_intervals', 'mean_silence_samples', 'speech_silence_ratio')


def rows(path):
    with path.open(encoding='utf-8-sig', newline='') as handle:
        return list(csv.DictReader(handle))


def cohort(version):
    return PROCESSED / ('FOLDS' if version == 'full' else f'DURATION_BIAS/{version}')


def write_rows(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8', newline='') as handle:
        out = csv.DictWriter(handle, fieldnames=list(data[0]))
        out.writeheader()
        out.writerows(data)


def legacy_blocks():
    names, collected = [], {key: [] for key in BLOCKS}
    for role, count in (('train', 478), ('val', 157), ('test', 168)):
        original = rows(ROOT / 'OLD' / f'{role}_filenames (2).csv')
        if len(original) != count:
            raise ValueError(f'Unexpected legacy list length for {role}')
        with zipfile.ZipFile(ROOT / 'features' / f'{role}_data_ml.zip') as archive:
            for block in BLOCKS:
                matrix = np.load(io.BytesIO(archive.read(f'{role}_data_{block}.npy')), allow_pickle=False)
                if matrix.shape != (count, LEGACY_WIDTHS[block]):
                    raise ValueError(f'Feature shape mismatch for {role}/{block}: {matrix.shape}')
                collected[block].append(matrix.astype(np.float32))
        names.extend(row['file_name'] for row in original)
    if len(set(names)) != len(names):
        raise ValueError('Legacy recording names must be unique')
    return np.array(names), {name: np.concatenate(parts) for name, parts in collected.items()}


class AcousticExtractor:
    """Paper's six blocks, with fixed-length inputs for the duration conditions."""

    def __init__(self):
        import librosa
        import torch
        import torchaudio
        from disvoice.prosody import Prosody
        from silero_vad import get_speech_timestamps, load_silero_vad

        torch.set_num_threads(1)
        self.torch, self.librosa = torch, librosa
        self.vad, self.speech_timestamps = load_silero_vad(), get_speech_timestamps
        self.prosody = Prosody()
        self.mfcc = torchaudio.transforms.MFCC(sample_rate=8000, n_mfcc=64, log_mels=True,
            melkwargs=dict(n_fft=20000, win_length=10000, hop_length=5000, n_mels=200))

    def extract(self, path, legacy_padding=False):
        lb = self.librosa
        x, _ = lb.load(path, sr=8000)
        if legacy_padding:
            x = x[:2400000]
            x = np.pad(x, (0, 2400000 - len(x)))
        wave = self.torch.from_numpy(x)
        spectrum = np.abs(lb.stft(x, n_fft=20000, win_length=10000, hop_length=5000))
        chroma = lb.feature.chroma_stft(S=spectrum**2, sr=8000, n_fft=20000, n_chroma=12)
        opts = dict(S=spectrum, sr=8000, n_fft=20000)
        spectral = np.concatenate([lb.feature.spectral_centroid(**opts), lb.feature.spectral_bandwidth(**opts),
            lb.feature.spectral_contrast(**opts, fmin=50), lb.feature.spectral_flatness(S=spectrum),
            lb.feature.spectral_rolloff(**opts)])
        crossings = lb.feature.zero_crossing_rate(x, frame_length=10000, hop_length=5000)
        speech = self.speech_timestamps(wave, self.vad, threshold=.6, sampling_rate=8000,
            min_speech_duration_ms=500, min_silence_duration_ms=1000)
        voiced = sum(entry['end'] - entry['start'] for entry in speech)
        quiet = len(x) - voiced
        simple = [voiced, len(speech), voiced / max(1, len(speech)), quiet, len(speech)+1,
                  quiet / (len(speech)+1), voiced / (quiet + 1e-6)]
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            prosody = self.prosody.prosody_static(path.as_posix(), plots=False)
        return {key: np.asarray(value, dtype=np.float32).ravel() for key, value in zip(BLOCKS,
            (self.mfcc(wave).numpy(), chroma, spectral, simple, crossings, prosody))}


def extract_version(version, indices):
    folder = RESULTS / 'features' / version
    folder.mkdir(parents=True, exist_ok=True)
    entries = rows(cohort(version) / 'recordings.csv')
    engine = AcousticExtractor()
    for i in indices or range(len(entries)):
        row = entries[i]
        target = folder / f'{i:04d}.npz'
        if target.exists():
            continue
        features = engine.extract(ROOT / row['audio'])
        if features['prosody'].shape != (103,):
            raise ValueError(f'Invalid DisVoice feature shape for {row["file_name"]}')
        temporary = target.with_suffix('.partial.npz')
        np.savez_compressed(temporary, file_name=row['file_name'], **features)
        os.replace(temporary, target)
        if (i + 1) % 50 == 0:
            print(f'{version}: extracted {i + 1}/{len(entries)}', flush=True)
    print(f'{version}: {len(list(folder.glob("[0-9]*.npz")))} of {len(entries)} feature files', flush=True)


def load_blocks(version):
    if version == 'full':
        return legacy_blocks()
    folder = RESULTS / 'features' / version
    expected = rows(cohort(version) / 'recordings.csv')
    data = {key: [] for key in BLOCKS}
    for i, row in enumerate(expected):
        with np.load(folder / f'{i:04d}.npz', allow_pickle=False) as entry:
            if entry['file_name'].item() != row['file_name']:
                raise ValueError('Cropped feature file does not match frozen recording order')
            for key in BLOCKS:
                data[key].append(entry[key])
    return np.array([row['file_name'] for row in expected]), {key: np.stack(value) for key, value in data.items()}


def matrix_for(blocks, group):
    keys = BLOCKS if group == 'all' else (group, 'zrc')
    names = []
    for key in keys:
        if key == 'simple':
            names.extend(SIMPLE_NAMES)
        elif key == 'prosody':
            names.extend(f'disvoice_{i:03d}' for i in range(blocks[key].shape[1]))
        else:
            names.extend(f'{key}_{i:05d}' for i in range(blocks[key].shape[1]))
    matrix = np.concatenate([blocks[key] for key in keys], axis=1)
    matrix[~np.isfinite(matrix)] = np.nan
    return matrix, np.array(names)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('version', choices=('15s', '20s', '30s'))
    parser.add_argument('--offset', type=int, default=0)
    parser.add_argument('--step', type=int, default=1)
    args = parser.parse_args()
    limit = len(rows(cohort(args.version) / 'recordings.csv'))
    extract_version(args.version, range(args.offset, limit, args.step))
