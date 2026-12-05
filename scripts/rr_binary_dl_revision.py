"""Train the paper's neural models on the frozen folds."""

import argparse
import json
import os
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path
from queue import Empty, Queue
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import torch
from filelock import FileLock

import rr_binary_deep as d
from rr_binary_acoustic_grid import recording_input
from rr_binary_classical import SEEDS, evaluation, split_rows
from rr_binary_features import ROOT, cohort, rows, write_rows


SCRATCH = ('mobilenet_large_logmel', 'mobilenet_large_mfcc', 'cnn_logmel', 'cnn_mfcc',
           'swishnet', 'swishnet_logmel')
WHOLE_RECORDING = ('mobilenet_large_recording_logmel', 'cnn_recording_logmel', 'swishnet_recording_logmel')
WAVE = ('wav2vec2_base', 'xlsr53')
REGIMES = {'scratch': SCRATCH, 'final_block': WAVE, 'full_encoder': WAVE}
LRS = {'scratch': (1e-4, 3e-4, 1e-3, 3e-3), 'final_block': (3e-6, 1e-5, 3e-5, 1e-4),
       'full_encoder': (3e-6, 1e-5, 3e-5, 1e-4)}
EPOCHS = 20
PATIENCE = 5
OUT = ROOT / 'outputs/neural'


def cells(whole_recording=False):
    regimes = {'scratch': WHOLE_RECORDING} if whole_recording else REGIMES
    return [(regime, model, subset, fold) for regime, models in regimes.items() for model in models
            for subset, fold in product(('matched', 'full'), range(1, 6))]


def model_root(output, regime):
    return output / ('full_encoder' if regime == 'full_encoder' else 'final_block_and_scratch')


def model_directory(output, cell):
    regime, model, subset, fold = cell
    return model_root(output, regime) / 'deep' / subset / model / f'fold_{fold}'


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def dump_json(path, value):
    temporary = path.with_suffix('.partial')
    temporary.write_text(json.dumps(value, indent=2) + '\n', encoding='utf-8')
    temporary.replace(path)


def csv_atomic(path, values):
    temporary = path.with_suffix('.partial.csv')
    write_rows(temporary, values)
    temporary.replace(path)


def configuration(cell, smoke):
    regime, name, _, _ = cell
    recorded = read_json(ROOT / 'protocol/neural_configs.json')[regime][name]
    if recorded['model'] != name or bool(recorded.get('full_finetune')) != (regime == 'full_encoder'):
        raise ValueError(f'Invalid model configuration for {cell}')
    if bool(recorded.get('frozen_prefix_cache')) != (regime == 'final_block'):
        raise ValueError(f'Invalid encoder prefix strategy for {cell}')
    return {**recorded, 'epochs': 1 if smoke else EPOCHS, 'patience': PATIENCE,
            'max_chunks': 24 if smoke else 0, 'lrs': list(LRS[regime]),
            'selection': ['balanced_accuracy', 'auroc'], 'selection_level': 'recording',
            'seeds': [SEEDS[0]] if smoke else list(SEEDS), 'frontend': d.MODEL_FRONTENDS[name]}


def configure_directory(output, cell, smoke):
    directory = model_directory(output, cell)
    directory.mkdir(parents=True, exist_ok=True)
    config = configuration(cell, smoke)
    path = directory / 'run_config.json'
    if path.exists() and read_json(path) != config:
        raise ValueError(f'Conflicting run settings for {directory}')
    if not path.exists():
        dump_json(path, config)
    return directory, config


def training_inputs(output, cell, device, smoke):
    directory, config = configure_directory(output, cell, smoke)
    args = SimpleNamespace(**(config | {'full_finetune': config.get('full_finetune', False),
        'gradient_accumulation': config.get('gradient_accumulation', 1),
        'gradient_checkpointing': config.get('gradient_checkpointing', False),
        'frozen_prefix_cache': config.get('frozen_prefix_cache', False), 'prefix_batch_size': 8,
        'model_cache': ROOT / '.tmp/rr_hf/hub', 'original_code': ROOT / '.tmp/rr_original'}))
    x, lengths, entries = d.load_chunks(config['frontend'])
    by_file = {}
    for i, row in enumerate(entries):
        by_file.setdefault(row['file_name'], []).append(i)
    if args.frozen_prefix_cache:
        x, lengths = d.load_frozen_prefix(args, x, lengths, entries, device)
    return directory, config, args, x, lengths, entries, by_file


def train_validation(cell):
    _, _, subset, fold = cell
    path = cohort('full') / f'fold_{fold}' / subset
    train, val = (rows(path / f'{role}.csv') for role in ('train', 'val'))
    if {r['subject'] for r in train} & {r['subject'] for r in val}:
        raise ValueError(f'Participant overlap in {path}')
    return train, val


def fit(directory, args, x, lengths, entries, by_file, cell, device, lr, seed, history, resume):
    train, val = train_validation(cell)
    model, weights, curve, epoch = d.train_model(args, x, lengths, entries, by_file, train, val,
                                                lr, seed, device, resume)
    csv_atomic(history, curve)
    info = dict(seed=seed, learning_rate=lr, epoch=epoch, epochs_run=len(curve),
                best_at_epoch_limit=epoch == EPOCHS, reached_epoch_limit=len(curve) == EPOCHS,
                validation=curve[epoch - 1])
    return model, weights, info


def select(directory, candidates, config):
    if [r['trial'] for r in candidates] != list(range(len(config['lrs']))):
        raise ValueError(f'Incomplete learning-rate search at {directory}')
    winner = max(candidates, key=lambda r: d.validation_rank(r['validation']))
    dump_json(directory / 'selection.json', {'config': config, 'winner': winner, 'candidates': candidates})
    return winner


def trial(directory, config, args, x, lengths, entries, by_file, cell, device, index):
    marker = directory / f'search_{index}.json'
    resume = directory / f'search_{index}_resume.pt'
    if not marker.exists():
        _, weights, info = fit(directory, args, x, lengths, entries, by_file, cell, device,
                               config['lrs'][index], SEEDS[0], directory / f'search_{index}.csv', resume)
        d.atomic_checkpoint(weights, directory / f'search_{index}.pt')
        dump_json(marker, dict(info, trial=index))
        resume.unlink(missing_ok=True)
    markers = [directory / f'search_{i}.json' for i in range(len(config['lrs']))]
    candidates = [read_json(p) for p in markers if p.exists()]
    best = max(candidates, key=lambda r: d.validation_rank(r['validation']))
    if not (directory / f'search_{best["trial"]}.pt').is_file() and not (directory / '42/model.pt').is_file():
        raise FileNotFoundError(f'Best checkpoint is absent for {directory}')
    for r in candidates:
        if r['trial'] != best['trial']:
            (directory / f'search_{r["trial"]}.pt').unlink(missing_ok=True)
    if len(candidates) == len(markers):
        select(directory, candidates, config)


def checkpoint(directory, config, args, x, lengths, entries, by_file, cell, device, seed):
    target = directory / str(seed)
    target.mkdir(exist_ok=True)
    model_file, ready = target / 'model.pt', target / 'trained.json'
    if ready.exists():
        if not model_file.is_file():
            raise FileNotFoundError(model_file)
        return
    marker = read_json(directory / 'selection.json')
    if marker['config'] != config:
        raise ValueError(f'Selection protocol changed for {directory}')
    winner = marker['winner']
    if seed == SEEDS[0]:
        candidate = directory / f'search_{winner["trial"]}.pt'
        if candidate.is_file():
            candidate.replace(model_file)
        if not model_file.is_file():
            raise FileNotFoundError(model_file)
        dump_json(ready, winner)
        return
    resume = target / 'resume.pt'
    _, weights, info = fit(directory, args, x, lengths, entries, by_file, cell, device,
                           winner['learning_rate'], seed, target / 'training.csv', resume)
    d.atomic_checkpoint(weights, model_file)
    dump_json(ready, info)
    resume.unlink(missing_ok=True)


def score(directory, config, args, x, lengths, entries, by_file, cell, device, seed):
    target = directory / str(seed)
    done = target / 'complete.json'
    if done.exists():
        return
    if any(not (directory / str(s) / 'trained.json').is_file() for s in config['seeds']):
        raise ValueError(f'Test prediction requested before checkpoint selection completed: {directory}')
    _, name, subset, fold = cell
    test = split_rows('full', fold, subset)['test']
    external = d.ext_records() if subset == 'full' else []
    data = test + external
    indices = [i for r in data for i in by_file[r['file_name']]]
    whole = recording_input(config['frontend'])
    model = d.create_model(name, args, None if whole else x.shape[-1]).to(device)
    weights = torch.load(target / 'model.pt', map_location='cpu', weights_only=True)
    model.load_state_dict(weights, strict=args.full_finetune or name not in d.HUB_IDS)
    p = np.full(len(entries), np.nan)
    p[indices] = d.infer(model, indices, x, lengths, entries, device, args.batch_size)
    excluded = {r['file_name'] for r in external}
    csv_atomic(target / ('recordings.csv' if whole else 'chunks.csv'), [dict(entries[i], probability_aphasia=p[i],
                comparison='external_dysarthria_only' if entries[i]['file_name'] in excluded else 'test')
                for i in indices])
    views = {'full_to_full' if subset == 'full' else 'matched_to_matched': test}
    if subset == 'full':
        views.update(full_to_matched=[r for r in test if r['matched_subset'] == 'True'],
                     external_dysarthria_only=external)
    tags = dict(model=name, subset=subset, fold=fold, seed=seed)
    predictions, metrics = [], []
    for comparison, records in views.items():
        r, m = evaluation(records, d.average_probabilities(records, by_file, p), **tags, comparison=comparison)
        predictions.extend(r)
        metrics.extend(m)
    csv_atomic(target / 'predictions.csv', predictions)
    csv_atomic(target / 'metrics.csv', metrics)
    if not whole:
        chunks, metrics = d.chunk_bias(test, entries, by_file, p, **tags)
        csv_atomic(target / 'chunk_bias_predictions.csv', chunks)
        csv_atomic(target / 'chunk_bias_metrics.csv', metrics)
    dump_json(done, read_json(target / 'trained.json'))


def audit(output, whole_recording=False):
    scheduled = cells(whole_recording)
    plan = [dict(regime=regime, model=name, subset=subset, fold=fold,
                 config=configuration((regime, name, subset, fold), False))
            for regime, name, subset, fold in scheduled]
    output.mkdir(parents=True, exist_ok=True)
    dump_json(output / 'experiment_plan.json', plan)
    print(f'{len(plan)} cells, {len(plan) * 3} scored checkpoints', flush=True)

def queue(args):
    if not args.smoke:
        audit(args.output, args.whole_recording)
    tasks = Queue()
    requested = [cell for cell in cells(args.whole_recording) if cell[0] in args.regimes
                 and (args.models is None or cell[1] in args.models)
                 and cell[2] in args.subsets and cell[3] in args.folds]
    if not requested:
        raise ValueError('No requested model and regime combinations are available')
    for cell in requested:
        tasks.put(cell)
    failures = []
    scripts = Path(__file__).resolve()
    executable = Path(sys.executable).with_name('python.exe') if Path(sys.executable).name == 'pythonw.exe' else sys.executable
    env = dict(os.environ, OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='2', USE_TF='0',
               CUBLAS_WORKSPACE_CONFIG=':4096:8', PYTHONIOENCODING='utf-8')

    def worker(device):
        while True:
            try:
                cell = tasks.get_nowait()
            except Empty:
                return
            regime, model, subset, fold = cell
            directory = model_directory(args.output, cell)
            directory.mkdir(parents=True, exist_ok=True)
            base = [str(executable), '-u', str(scripts), 'worker', '--output', str(args.output),
                    '--regimes', regime, '--models', model, '--subsets', subset, '--folds', str(fold),
                    '--devices', device]
            if args.whole_recording:
                base.append('--whole-recording')
            if args.smoke:
                base.append('--smoke')
            seeds = SEEDS[:1] if args.smoke else SEEDS
            stages = [(f'trial-{i}', (directory / f'search_{i}.json').is_file() and
                       (directory / 'selection.json').is_file()) for i in range(len(LRS[regime]))]
            stages.extend((f'fit-{s}', (directory / str(s) / 'trained.json').is_file()) for s in seeds)
            stages.extend((f'score-{s}', (directory / str(s) / 'complete.json').is_file()) for s in seeds)
            with (directory / 'queue.log').open('a', encoding='utf-8', buffering=1) as log:
                for stage, done in stages:
                    if done:
                        continue
                    print(f'{cell}: {stage} on {device}', flush=True)
                    result = subprocess.run([*base, '--phase', stage], cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                            env=env, creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0)
                    if result.returncode:
                        failures.append((cell, stage, result.returncode))
                        break
    with FileLock(args.output / '.queue.lock', timeout=0), ThreadPoolExecutor(max_workers=len(args.devices)) as pool:
        list(pool.map(worker, args.devices))
    dump_json(args.output / 'queue_outcome.json', {'failed': failures})
    if failures:
        raise RuntimeError(f'{len(failures)} cells require resumption; see queue_outcome.json and per-fold logs')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('audit', 'queue', 'worker'))
    parser.add_argument('--output', type=Path, default=OUT)
    parser.add_argument('--devices', nargs='+', default=['cuda:0'])
    parser.add_argument('--regimes', nargs='+', choices=REGIMES, default=list(REGIMES))
    parser.add_argument('--models', nargs='+', choices=(*SCRATCH, *WAVE, *WHOLE_RECORDING))
    parser.add_argument('--whole-recording', action='store_true',
                        help='Use the supplementary whole-recording log-mel CNN, MobileNet and SwishNet models')
    parser.add_argument('--subsets', nargs='+', choices=('full', 'matched'), default=['full', 'matched'])
    parser.add_argument('--folds', nargs='+', type=int, choices=range(1, 6), default=list(range(1, 6)))
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--phase', help='Single worker phase, e.g. trial-0, fit-42 or score-42')
    args = parser.parse_args()
    if len(args.devices) != len(set(args.devices)):
        parser.error('Assign at most one worker per device')
    args.output.mkdir(parents=True, exist_ok=True)
    if args.stage == 'audit':
        audit(args.output, args.whole_recording)
    elif args.stage == 'queue':
        queue(args)
    else:
        if args.models is None:
            parser.error('The worker stage requires a model')
        regime, model, subset, fold, device = (r[0] for r in
            (args.regimes, args.models, args.subsets, args.folds, args.devices))
        cell = regime, model, subset, fold
        if cell not in cells(args.whole_recording):
            parser.error(f'Invalid model and regime configuration: {cell}')
        phase, value = args.phase.split('-')
        operation = {'trial': trial, 'fit': checkpoint, 'score': score}[phase]
        torch.set_num_threads(2)
        device = torch.device(device)
        if device.type == 'cuda':
            torch.cuda.set_device(device)
        directory, *_ = configure_directory(args.output, cell, args.smoke)
        with FileLock(directory / '.cell.lock', timeout=0):
            values = training_inputs(args.output, cell, device, args.smoke)
            operation(*values, cell, device, int(value))


if __name__ == '__main__':
    main()
