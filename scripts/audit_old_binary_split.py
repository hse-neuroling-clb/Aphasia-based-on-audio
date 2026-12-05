"""Audit legacy binary split lists without changing labels or source data."""
from __future__ import annotations

import collections
import csv
import json
import sys
import wave
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.prepare_alternative_severity import (
    DEFAULT_WORKBOOK, attach_new_coding, file_sha256, load_revised_coding,
)


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path, rows, fields):
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    split_dir = ROOT / "ALL" if (ROOT / "ALL").is_dir() else ROOT / "OLD"
    out = ROOT / "report" / "old_binary_split_audit"
    out.mkdir(parents=True, exist_ok=True)
    source = read_csv(ROOT / "data/processed/metadata.csv")
    patients, normal_refs, missing_severity = load_revised_coding(DEFAULT_WORKBOOK)
    workbook_hash = file_sha256(DEFAULT_WORKBOOK)
    revised, _ = attach_new_coding(source, patients, normal_refs, workbook_hash, missing_severity)
    metadata = {r["audio_stem"]: r for r in revised}
    cached = read_csv(ROOT / "data/codings/new_coding_v2/severity/metadata.csv")
    cached_by_stem = {r["audio_stem"]: r for r in cached}
    cache_differences = [r["audio_stem"] for r in revised if any(
        r[k] != cached_by_stem.get(r["audio_stem"], {}).get(k)
        for k in ("coding_workbook_sha256", "target_v2_aphasia_presence", "target_v2_dysarthria_presence", "severity_v2_source_row")
    )]
    rows = []
    raw_root = DEFAULT_WORKBOOK.parent
    for split in ("train", "val", "test"):
        paths = sorted(split_dir.glob(f"{split}_filenames*.csv"))
        if len(paths) != 1:
            raise ValueError(f"Expected one {split} list in {split_dir}; found {paths}")
        for line, old in enumerate(read_csv(paths[0]), 2):
            name = old["file_name"]
            m = metadata.get(Path(name).stem, {})
            wav = ROOT / "data/processed" / m.get("audio", "__missing__")
            raw = raw_root / m.get("source_audio", "__missing__")
            errors = []
            if not m:
                errors.append("missing_metadata")
            if old["label"] not in {"0", "1"}:
                errors.append("invalid_binary_label")
            if not wav.is_file():
                errors.append("missing_wav")
            else:
                try:
                    with wave.open(str(wav), "rb") as audio:
                        params = (audio.getnchannels(), audio.getsampwidth(), audio.getframerate())
                        if params != (1, 2, 16000) or audio.getnframes() <= 0:
                            errors.append("invalid_wav_format")
                        remaining = audio.getnframes()
                        while remaining:
                            count = min(remaining, 16000 * 60)
                            payload = audio.readframes(count)
                            if len(payload) != count * audio.getnchannels() * audio.getsampwidth():
                                errors.append("truncated_wav")
                                break
                            remaining -= count
                        if audio.getnframes() != int(m["num_frames"]):
                            errors.append("wav_metadata_frame_mismatch")
                except (OSError, EOFError, wave.Error, ValueError) as exc:
                    errors.append(f"wav_error:{exc}")
            if not raw.is_file():
                errors.append("missing_raw_audio")
            expected = m.get("target_v2_aphasia_presence", "")
            status = "unresolved_revised_diagnosis" if expected == "" else (
                "confirmed_label_mismatch" if old["label"] != expected else "label_agrees")
            diagnosis = {"0": "aphasia_only", "1": "aphasia_and_dysarthria", "2": "dysarthria_only"}.get(m.get("severity_v2_disorder_type_raw"), "")
            if expected == "0" and not diagnosis:
                diagnosis = "no_speech_language_disorder"
            rows.append(dict(
                split=split, list_file=str(paths[0].relative_to(ROOT)), list_row=line,
                file_name=name, old_label=old["label"], revised_aphasia_label=expected,
                revised_dysarthria_label=m.get("target_v2_dysarthria_presence", ""),
                diagnosis=diagnosis, status=status, subject=m.get("subject", ""),
                wav_exists=wav.is_file(), raw_exists=raw.is_file(),
                wav_path=str(wav.relative_to(ROOT)), raw_path=str(raw.relative_to(ROOT)),
                revised_match_method=m.get("severity_v2_match_method", ""),
                revised_source_sheet=m.get("severity_v2_source_sheet", ""),
                revised_source_row=m.get("severity_v2_source_row", ""),
                original_aphasia_class=m.get("target_aphasia_class_id", ""),
                original_aphasia_severity=m.get("target_aphasia_severity", ""),
                original_dysarthria=m.get("target_dysarthria", ""),
                original_source_sheet=m.get("metadata_source_sheet", ""),
                original_source_row=m.get("metadata_source_row", ""),
                structural_errors=";".join(errors),
            ))
    fields = list(rows[0])
    write_csv(out / "recording_audit.csv", rows, fields)
    for status, filename in (("confirmed_label_mismatch", "confirmed_label_errors.csv"),
                             ("unresolved_revised_diagnosis", "unresolved_labels.csv")):
        write_csv(out / filename, [r for r in rows if r["status"] == status], fields)
    file_counts = collections.Counter(r["file_name"] for r in rows)
    subject_splits = collections.defaultdict(set)
    for r in rows:
        subject_splits[r["subject"]].add(r["split"])
    mismatches = [r for r in rows if r["status"] == "confirmed_label_mismatch"]
    unresolved = [r for r in rows if r["status"] == "unresolved_revised_diagnosis"]
    summary = dict(
        split_directory=str(split_dir.relative_to(ROOT)), workbook=str(DEFAULT_WORKBOOK.relative_to(ROOT)),
        workbook_sha256=workbook_hash, cached_coding_differences=cache_differences,
        total_recordings=len(rows), unique_filenames=len(file_counts), subjects=len(subject_splits),
        structural_errors=[r for r in rows if r["structural_errors"]],
        duplicate_filenames={k: v for k, v in file_counts.items() if v > 1},
        subjects_in_multiple_splits={k: sorted(v) for k, v in subject_splits.items() if len(v) > 1},
        status_counts=dict(collections.Counter(r["status"] for r in rows)),
        mismatched_subjects=sorted({r["subject"] for r in mismatches}),
        unresolved_subjects={s: dict(recordings=sum(r["subject"] == s for r in unresolved),
                                   old_labels=sorted({r["old_label"] for r in unresolved if r["subject"] == s}))
                             for s in sorted({r["subject"] for r in unresolved})},
        per_split={s: dict(recordings=sum(r["split"] == s for r in rows),
                           statuses=dict(collections.Counter(r["status"] for r in rows if r["split"] == s)))
                   for s in ("train", "val", "test")},
        available_recordings_not_in_old_split=sorted(set(metadata) - {Path(r["file_name"]).stem for r in rows}),
    )
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    lines = [
        "Legacy binary aphasia split audit", "",
        f"Input directory: {summary['split_directory']}.",
        f"Diagnosis source: {summary['workbook']}.",
        f"Workbook SHA256: {workbook_hash}",
        f"Cached diagnostic records differing from the workbook: {len(cache_differences)}.", "",
        f"{len(rows)} entries, {len(file_counts)} unique recordings, {len(subject_splits)} subjects.",
        f"Missing raw audio, missing WAV, invalid/truncated WAV or other structural issues: {len(summary['structural_errors'])}.",
        f"Repeated filenames: {len(summary['duplicate_filenames'])}; subjects across splits: {len(summary['subjects_in_multiple_splits'])}.",
        "WAV check reads every declared PCM frame and checks mono/16kHz/16-bit format and metadata frame count.",
        "Raw audio check establishes file availability; raw containers were not decoded again.", "",
        "split | recordings | label agrees | confirmed error | unresolved",
    ]
    for split, item in summary["per_split"].items():
        c = item["statuses"]
        lines.append(f"{split} | {item['recordings']} | {c.get('label_agrees', 0)} | {c.get('confirmed_label_mismatch', 0)} | {c.get('unresolved_revised_diagnosis', 0)}")
    lines.extend([
        "", f"Confirmed errors: {len(mismatches)} recordings from {len(summary['mismatched_subjects'])} subjects.",
        "Confirmed mismatches are listed in confirmed_label_errors.csv.",
        f"Unresolved: {len(unresolved)} recordings from {len(summary['unresolved_subjects'])} subjects.",
        "Records with unavailable revised diagnoses are listed in unresolved_labels.csv.",
    ])
    (out / "audit_report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ("total_recordings", "unique_filenames", "subjects", "status_counts", "per_split", "duplicate_filenames", "subjects_in_multiple_splits", "cached_coding_differences")}, indent=2))
    print(f"Structural errors: {len(summary['structural_errors'])}; outputs: {out}")


if __name__ == "__main__":
    main()
