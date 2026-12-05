"""Reproduce the frozen binary-aphasia paper experiments."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('stage', choices=('folds', 'classical', 'neural', 'chunk-baseline', 'external', 'report', 'all'))
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--fold-python', default=sys.executable,
                        help='Python interpreter with the pinned fold generation dependencies')
    parser.add_argument('--dry-run', action='store_true', help='Print commands without starting jobs')
    args = parser.parse_args()

    def run(script, *options, python=sys.executable):
        command = [python, str(ROOT / 'scripts' / script), *options]
        print(shlex.join(command), flush=True)
        if not args.dry_run:
            subprocess.run(command, cwd=ROOT, check=True)

    if args.stage in ('folds', 'all'):
        if not (ROOT / 'data/processed/metadata.csv').is_file():
            run('preprocess_data.py', python=args.fold_python)
        if not (ROOT / 'data/codings/new_coding_v2/severity/metadata.csv').is_file():
            run('prepare_alternative_severity.py', python=args.fold_python)
        if not (ROOT / 'report/old_binary_split_audit/confirmed_label_errors.csv').is_file():
            run('audit_old_binary_split.py', python=args.fold_python)
        if not (ROOT / 'OLD/PROCESSED/all_audio.csv').is_file():
            run('prepare_old_binary_lists.py', python=args.fold_python)
        destination = ROOT / 'OLD/PROCESSED/FOLDS'
        if args.dry_run:
            run('make_old_binary_folds.py', '--output', '<temporary-fold-directory>', python=args.fold_python)
        else:
            expected = json.loads((ROOT / 'protocol/fold_manifest.json').read_text(encoding='utf-8'))
            with TemporaryDirectory(prefix='paper-folds-', dir=destination.parent) as directory:
                generated = Path(directory)
                run('make_old_binary_folds.py', '--output', str(generated), python=args.fold_python)
                actual = json.loads((generated / 'manifest.json').read_text(encoding='utf-8'))
                if actual['assignment_sha256'] != expected['assignment_sha256']:
                    raise SystemExit('The rebuilt assignment differs from the paper assignment. Check the fold inputs and interpreter.')
                core_exports = [generated / name for name in ('participants.csv', 'recordings.csv', 'matched_pairs.csv')]
                core_exports.extend(generated.glob('fold_*/*/*.csv'))
                for source in core_exports:
                    existing = destination / source.relative_to(generated)
                    if existing.is_file() and existing.read_bytes() != source.read_bytes():
                        raise SystemExit(f'Existing fold file differs from the rebuilt export: {existing}')
                for source in generated.rglob('*'):
                    existing = destination / source.relative_to(generated)
                    if source.is_file() and not existing.exists():
                        existing.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copyfile(source, existing)
        run('prepare_duration_bias.py', '--durations', '15', '20', '30', '--seed', '42', python=args.fold_python)
        if not args.dry_run:
            hashes = json.loads((ROOT / 'protocol/analysis_input_hashes.json').read_text(encoding='utf-8'))
            for name, expected in hashes.items():
                with (ROOT / name).open('rb') as stream:
                    if file_digest(stream, 'sha256').hexdigest() != expected:
                        raise ValueError(f'Study input differs from the paper input: {name}')

    if args.stage in ('classical', 'all'):
        for duration in ('15s', '20s', '30s'):
            run('rr_binary_features.py', duration)
        run('rr_binary_flaml.py')
        run('rr_binary_flaml_refit.py', 'refit')
        run('rr_binary_demographics.py')
        run('rr_binary_classical_train_only.py', '--flaml-source', 'outputs/classical')

    if args.stage in ('neural', 'all'):
        for models in (('mobilenet_large_logmel', 'mobilenet_large_mfcc', 'cnn_logmel', 'cnn_mfcc',
                        'swishnet', 'swishnet_logmel', 'wav2vec2_base'), ('xlsr53',)):
            run('rr_binary_dl_revision.py', 'queue', '--models', *models, '--devices', args.device)
        run('rr_binary_dl_revision.py', 'queue', '--whole-recording', '--output', 'outputs/whole_recordings',
            '--devices', args.device)

    if args.stage in ('chunk-baseline', 'all'):
        run('rr_binary_flaml_chunks.py')

    if args.stage in ('external', 'all'):
        run('rr_binary_dl_revision_report.py', 'prepare')
        run('rr_binary_flaml_refit.py', 'external')
        run('rr_binary_dl_revision_report.py', 'score', '--device', args.device)
        run('rr_binary_dl_revision_report.py', 'score', '--whole-recording', '--output', 'outputs/whole_recordings',
            '--device', args.device)

    if args.stage in ('report', 'all'):
        run('paper_analysis.py', 'all')
        run('rr_binary_external_healthy_october.py', '--output', 'outputs/paper/external')


if __name__ == '__main__':
    main()
