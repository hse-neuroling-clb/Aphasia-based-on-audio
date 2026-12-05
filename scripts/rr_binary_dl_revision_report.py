"""Score the paper’s external cohorts with the saved neural checkpoints."""

import argparse
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from rr_binary_classical import SEEDS, evaluation
from rr_binary_dl_revision import OUT, REGIMES, ROOT, WHOLE_RECORDING, model_directory, model_root
from rr_binary_features import RESULTS, rows, write_rows


def configurations(whole_recording=False):
    if whole_recording:
        yield from (('scratch', name, 'whole_recording') for name in WHOLE_RECORDING)
        return
    yield from ((regime, name, 'full_encoder' if regime == 'full_encoder' else 'final_block_and_scratch')
                for regime, models in REGIMES.items() for name in models)


def out_rows(rows_in, regime, name):
    for r in rows_in:
        yield {'regime': regime, 'configuration': name, 'learner': name,
               **{column: r[column] for column in ('fold', 'seed', 'level', 'file_name', 'subject', 'label',
                                                  'probability_aphasia', 'prediction')}}


def score_external(output, device, whole_recording=False):
    from rr_binary_external import deep

    destination = output / 'external'
    models = list(configurations(whole_recording))
    cohorts = ('october',) if whole_recording else ('october', 'stroke_interview')
    for name in cohorts:
        records = rows(RESULTS / f'external_{name}/recordings.csv')
        suffix = '-october' if name == 'october' else '-stroke-' + sha256(
            ''.join(r['pcm_sha256'] for r in records).encode()).hexdigest()[:12]
        eligible = None if name == 'october' else {
            r['subject']: int(r['test_fold']) for r in records if r['test_fold']}
        independent = {r['file_name'] for r in records if name == 'october' or r['evaluation'] == 'independent'}
        outputs = []
        for regime, model, display in models:
            temp = destination / name / f'{display}_{model}.csv'
            if not temp.is_file():
                args = SimpleNamespace(deep=[model], device=device, original_code=ROOT / '.tmp/rr_original',
                                       model_cache=ROOT / '.tmp/rr_hf/hub')
                predictions = []
                for heldout, p, tags in deep(records, args, model_root(output, regime),
                                              cache_suffix=suffix, eligible_folds=eligible):
                    use = [i for i, r in enumerate(heldout) if r['file_name'] in independent]
                    if use:
                        scores, _ = evaluation([heldout[i] for i in use], np.asarray(p)[use], **tags)
                        predictions.extend(out_rows(scores, display, model))
                verify_external(predictions, records, independent)
                temporary = temp.with_suffix('.partial.csv')
                write_rows(temporary, predictions)
                temporary.replace(temp)
            data = rows(temp)
            verify_external(data, records, independent)
            outputs.extend(data)
            print(f'External {name}: {display}/{model}', flush=True)
        write_rows(destination / f'{name}_fold_seed.csv', outputs)
    data = []
    for regime, model, display in models:
        for fold in range(1, 6):
            for seed in SEEDS:
                path = model_directory(output, (regime, model, 'full', fold)) / str(seed) / 'predictions.csv'
                data.extend(out_rows((r for r in rows(path) if r['comparison']=='external_dysarthria_only'),
                                    display, model))
    write_rows(destination / 'dysarthria_only_fold_seed.csv', data)


def verify_external(predictions, records, eligible):
    target = [(r['subject'], r['file_name']) for r in records if r['file_name'] in eligible]
    wanted = {(str(fold), str(seed), *r) for fold in range(1,6) for seed in SEEDS
              for r in [*target, *((subject, '') for subject in sorted({p[0] for p in target}))]}
    keys = [tuple(str(r[k]) for k in ('fold', 'seed', 'subject', 'file_name')) for r in predictions]
    if len(keys) != len(wanted) or set(keys) != wanted:
        raise ValueError('External predictions do not match the frozen cohort and all 15 fits')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('prepare', 'score'))
    parser.add_argument('--output', type=Path, default=OUT)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--whole-recording', action='store_true')
    args = parser.parse_args()
    if args.stage == 'prepare':
        from rr_binary_external import external_records
        from rr_binary_stroke_external import prepare

        external_records()
        prepare()
    else:
        score_external(args.output, args.device, args.whole_recording)


if __name__ == '__main__':
    main()
