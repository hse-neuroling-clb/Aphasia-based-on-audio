"""Score the stroke interviews with the frozen paper checkpoints."""

from hashlib import file_digest
import json
from pathlib import Path
import soundfile as sf
import soxr

from rr_binary_external import pcm_digest
from rr_binary_features import RESULTS, ROOT, cohort, rows, write_rows


SOURCE = ROOT / 'data/external/stroke_interview'
OUTPUT = RESULTS / 'external_stroke_interview'


def prepare():
    source = json.loads((SOURCE / 'source_manifest.json').read_text(encoding='utf-8-sig'))
    frozen = cohort('full')
    seen = {pcm_digest(ROOT / row['audio']) for row in rows(frozen / 'recordings.csv')}
    october = RESULTS / 'external_october/recordings.csv'
    if october.is_file():
        seen.update(r['pcm_sha256'] for r in rows(october))
    target = SOURCE / 'pcm16_16k'
    target.mkdir(parents=True, exist_ok=True)
    prepared = []
    for row in sorted(source, key=lambda item: item['file_name']):
        if row['linked_internal_subject']:
            continue
        name = row['file_name']
        if Path(name).name != name or row['source_disorder_code'] not in (0, 1) or row['label'] != 1:
            raise ValueError(f'Invalid source entry: {name}')
        raw = SOURCE / 'raw' / name
        if raw.stat().st_size != row['source_bytes']:
            raise ValueError(f'Source size mismatch: {name}')
        with raw.open('rb') as handle:
            raw_digest = file_digest(handle, 'sha256').hexdigest()
        signal, rate = sf.read(raw, dtype='float32', always_2d=True)
        mono = signal.mean(axis=1)
        signal_16k = soxr.resample(mono, rate, 16000) if rate != 16000 else mono
        audio = target / name
        temporary = audio.with_suffix('.partial')
        sf.write(temporary, signal_16k, 16000, subtype='PCM_16', format='WAV')
        temporary.replace(audio)
        digest = pcm_digest(audio)
        if digest in seen:
            raise ValueError(f'Exact PCM duplicate in the evaluation or reference cohorts: {name}')
        seen.add(digest)
        prepared.append(dict(**row, audio=audio.relative_to(ROOT).as_posix(),
                             evaluation='independent', test_fold='',
                             pcm_sha256=digest, raw_sha256=raw_digest, original_sample_rate=rate, original_channels=signal.shape[1],
                             duration_seconds=len(signal_16k) / 16000))
    if len(prepared) != 10 or len({r['subject'] for r in prepared}) != 10:
        raise ValueError('Expected one stroke interview per participant')
    manifest = OUTPUT / 'recordings.csv'
    if manifest.is_file():
        previous = rows(manifest)
        if previous != [{k: str(v) for k, v in row.items()} for row in prepared]:
            raise ValueError('Prepared inputs differ from the existing evaluation manifest')
    else:
        write_rows(manifest, prepared)
    print(f"Prepared {len(prepared)} WAVs, {sum(r['evaluation']=='independent' for r in prepared)} independent. "
          f"Audio duration {sum(r['duration_seconds'] for r in prepared)/60:.1f} min.", flush=True)
