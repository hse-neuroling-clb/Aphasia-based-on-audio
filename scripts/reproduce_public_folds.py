"""Rebuild the study folds from the published metadata CSVs."""
import argparse
from collections import defaultdict
import csv
from hashlib import file_digest
import json
from pathlib import Path

from make_old_binary_folds import ROTATIONS, assign_folds, optimal_matching, read_csv, recording_summary, validate


ROOT = Path(__file__).resolve().parents[1]


def write_csv(path, fields, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator='\n')
        writer.writeheader()
        writer.writerows(records)


def flag(value):
    return {'false': False, 'true': True}[value]


def load_inputs(metadata):
    inputs = sorted(read_csv(metadata / 'main_fold_inputs.csv'), key=lambda r: int(r['solver_order']))
    if [int(r['solver_order']) for r in inputs] != list(range(1, len(inputs) + 1)):
        raise ValueError('The solver order must contain a consecutive index for each participant')
    public_ids = {row['participant_id']: f"{int(row['solver_order']):04d}" for row in inputs}
    if len(public_ids) != len(inputs):
        raise ValueError('Duplicate participant IDs')
    display_ids = {subject: name for name, subject in public_ids.items()}
    files = read_csv(metadata / 'main_recordings.csv')
    by_subject = defaultdict(list)
    recordings = []
    for row in files:
        subject = public_ids[row['participant_id']]
        recording = dict(file_name=row['recording_id'], subject=subject, stimulus=row['stimulus'],
                         duration_seconds=float(row['duration_seconds']),
                         noise_floor_proxy_dbfs=float(row['noise_floor_proxy_dbfs']),
                         diagnosis_verified=flag(row['diagnosis_verified']))
        by_subject[subject].append(recording)
        recordings.append(recording)
    if by_subject.keys() != display_ids.keys():
        raise ValueError('Each participant must have at least one recording')
    participants = []
    for row in inputs:
        subject = public_ids[row['participant_id']]
        members = by_subject[subject]
        participants.append(dict(
            subject=subject, label=int(row['aphasia_label']), sex=row['matching_sex'],
            age_years=float(row['age_years']) if row['age_years'] else None,
            healthy_control=flag(row['healthy_control']),
            diagnosis_verified=all(r['diagnosis_verified'] for r in members),
            matched_subset=False, pair_id='', base_fold=0, **recording_summary(members)))
    return participants, recordings, display_ids


def export_folds(output, participants, recordings, pairs, ids):
    by_subject = {p['subject']: p for p in participants}
    fields = ('participant_id', 'base_fold', 'pair_id')
    projected = [dict(participant_id=ids[p['subject']], base_fold=p['base_fold'], pair_id=p['pair_id'])
                 for p in participants]
    write_csv(output / 'participants.csv', fields, projected)
    write_csv(output / 'matched_pairs.csv', ('pair_id', 'control_id', 'aphasia_id', 'base_fold'),
              (dict(pair_id=p['pair_id'], control_id=ids[p['control_subject']],
                    aphasia_id=ids[p['aphasia_subject']], base_fold=by_subject[p['control_subject']]['base_fold'])
               for p in pairs))
    for run, rotation in enumerate(ROTATIONS, 1):
        for subset in ('full', 'matched'):
            groups = {role: [] for role in ('train', 'val', 'test')}
            for r in recordings:
                p = by_subject[r['subject']]
                if subset == 'full' or p['matched_subset']:
                    groups[rotation[p['base_fold'] - 1]].append(
                        dict(recording_id=r['file_name'], participant_id=ids[r['subject']], aphasia_label=p['label']))
            for role, records in groups.items():
                write_csv(output / f'fold_{run}' / subset / f'{role}.csv',
                          ('recording_id', 'participant_id', 'aphasia_label'), records)


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--metadata-dir', type=Path, default=ROOT / 'metadata')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        parser.error('Choose a new or empty output directory')
    participants, recordings, ids = load_inputs(args.metadata_dir)
    pairs, _ = optimal_matching(participants)
    assign_folds(participants, pairs, seed=42)
    validate(participants, recordings, pairs)
    export_folds(args.output, participants, recordings, pairs, ids)
    checksums = ROOT / 'protocol/public_folds_sha256.json'
    if checksums.exists():
        expected = json.loads(checksums.read_text(encoding='utf-8'))
        for name, digest in expected.items():
            with (args.output / name).open('rb') as stream:
                if file_digest(stream, 'sha256').hexdigest() != digest:
                    raise RuntimeError(f'Rebuilt fold file differs from the paper assignment: {name}')
    print(f'{len(recordings)} recordings, {len(participants)} participants, {len(pairs)} matched pairs.')


if __name__ == '__main__':
    main()
