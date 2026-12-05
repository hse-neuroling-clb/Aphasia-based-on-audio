"""Evaluate frozen models on the separately provided, previously labeled audio."""
from collections import defaultdict
from hashlib import sha256
import json
from types import SimpleNamespace
import wave

import joblib
import numpy as np

from rr_binary_classical import transform
from rr_binary_features import AcousticExtractor, ROOT, RESULTS, cohort, matrix_for, rows, write_rows

EXTERNAL = ROOT / 'data/external/ml_aphasia_2026-10-21'
LABELS = ROOT / 'outputs/external_aphasia_2026-10-21/binary_reference_labels.json'
OUT = RESULTS / 'external_october'


def pcm_digest(filename):
    with wave.open(str(filename), 'rb') as wav:
        return sha256(wav.readframes(wav.getnframes())).hexdigest()


def external_records(out=OUT):
    dataset = json.loads((EXTERNAL / 'manifest.json').read_text(encoding='utf-8'))
    coding = json.loads(LABELS.read_text(encoding='utf-8'))
    refs = {r['id']: r['reference_presence'] for r in coding['references'] if r['level'] == 'recording'}
    entries = []
    cohort_hashes = {pcm_digest(ROOT / row['audio']) for row in rows(cohort('full') / 'recordings.csv')}
    for r in dataset['recordings']:
        name = r['recording_id']
        if refs[name] != 'non_aphasia':
            continue
        audio = EXTERNAL / r['audio']
        digest = pcm_digest(audio)
        if digest in cohort_hashes:
            raise ValueError(f'Exact audio duplicate with frozen cohort: {name}')
        if digest != r['pcm_sha256']:
            raise ValueError(f'Audio differs from supplied external manifest: {name}')
        entries.append(dict(file_name=name, audio=audio.relative_to(ROOT).as_posix(), subject=r['participant'],
                            label={'aphasia': 1, 'non_aphasia': 0}[refs[name]],
                            numeric_id_collision=r['numeric_id_collision'], pcm_sha256=digest))
    if len(entries) != 20 or len({r['subject'] for r in entries}) != 20:
        raise ValueError('Expected 20 independent October healthy controls')
    write_rows(out / 'recordings.csv', entries)
    return entries


def classical(records, *, cache_dir=None, validation_only=False, eligible_folds=None, feature_sets=None):
    cache = (OUT if cache_dir is None else cache_dir) / 'acoustic_features.npz'
    if not cache.exists():
        extractor = AcousticExtractor()
        features = [extractor.extract(ROOT / row['audio'], legacy_padding=True) for row in records]
        np.savez_compressed(cache, file_names=[r['file_name'] for r in records],
                            **{key: np.stack([r[key] for r in features]) for key in features[0]})
    with np.load(cache, allow_pickle=False) as data:
        if data['file_names'].tolist() != [r['file_name'] for r in records]:
            raise ValueError('External feature cache has different filenames')
        for folder in sorted((RESULTS / 'classical/full/full').iterdir()):
            if folder.name == 'metadata' or (feature_sets is not None and folder.name not in feature_sets):
                continue
            features, _ = matrix_for(data, folder.name)
            for fold_dir in sorted(folder.glob('fold_*')):
                if not (fold_dir / 'complete.json').exists():
                    continue
                fold = int(fold_dir.name.rsplit('_', 1)[1])
                indices = [i for i, row in enumerate(records)
                           if eligible_folds is None or eligible_folds.get(row['subject'], fold) == fold]
                heldout = [records[i] for i in indices]
                if not heldout:
                    continue
                for checkpoint in fold_dir.glob('*.joblib'):
                    model, seed = checkpoint.stem.rsplit('_', 1)
                    bundle = joblib.load(checkpoint)
                    if validation_only and not bundle['selected']:
                        continue
                    x = transform(features[indices], bundle['medians'], bundle['columns'])
                    p = bundle['estimator'].predict_proba(x)[:, 1]
                    yield heldout, p, dict(category='classical', feature_set=folder.name, model=model, fold=fold,
                        seed=seed, validation_winner=bundle['selected'])


def deep(records, args, root=RESULTS, *, cache_suffix='-october', eligible_folds=None):
    import torch
    from rr_binary_deep import HUB_IDS, MODEL_FRONTENDS, create_model, infer, load_chunks, load_frozen_prefix

    torch.set_num_threads(2)
    device = torch.device(args.device)
    for name in args.deep:
        frontend = MODEL_FRONTENDS[name]
        cache, size, entries = load_chunks(frontend, records, suffix=cache_suffix)
        options = SimpleNamespace(model=name, model_cache=args.model_cache, original_code=args.original_code,
                                  prefix_batch_size=4, unfreeze_layers=1, frozen_prefix_cache=False)
        allocations = defaultdict(list)
        for i, row in enumerate(entries):
            allocations[row['file_name']].append(i)
        for checkpoint in sorted((root / 'deep/full' / name).rglob('model.pt')):
            if not (checkpoint.parent / 'complete.json').exists():
                continue
            fold = int(checkpoint.parents[1].name.rsplit('_',1)[1])
            seed = checkpoint.parent.name
            config = json.loads((checkpoint.parents[1] / 'selection.json').read_text(encoding='utf-8'))['config']
            options.unfreeze_layers = config['unfreeze_layers']
            options.frozen_prefix_cache = config.get('frozen_prefix_cache', False)
            options.full_finetune = config.get('full_finetune', False)
            x, lengths = load_frozen_prefix(options, cache, size, entries, device, suffix=cache_suffix) if options.frozen_prefix_cache else (cache, size)
            model = create_model(name, options, None if isinstance(x, list) else x.shape[-1]).to(device)
            state = torch.load(checkpoint, weights_only=True, map_location='cpu')
            model.load_state_dict(state, strict=options.full_finetune or name not in HUB_IDS)
            heldout = [r for r in records if eligible_folds is None or eligible_folds.get(r['subject'], fold) == fold]
            if not heldout:
                continue
            groups = [allocations[r['file_name']] for r in heldout]
            indices = [i for group in groups for i in group]
            p = infer(model, indices, x, lengths, entries, device, min(8, config['batch_size']))
            probabilities = [group.mean() for group in np.split(p, np.cumsum([len(g) for g in groups])[:-1])]
            yield heldout, probabilities, dict(
                category='deep', feature_set='', model=name, fold=fold, seed=seed, validation_winner=True)
            del model
