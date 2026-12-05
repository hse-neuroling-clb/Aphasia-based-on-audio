from __future__ import annotations

import argparse
import collections
import csv
import json
import math
import os
import re
import shutil
import subprocess
import wave
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Any, Iterable

from openpyxl import load_workbook


DEFAULT_RAW_DIR = Path("AphasiaVoice-20260716T092514Z-1-001") / "AphasiaVoice"
DEFAULT_OUTPUT_DIR = Path("data") / "processed"
MISSING_MARKERS = {"", "na", "n/a", "none", "null", "nan"}
TARGET_CLASS_NAMES = {
    0: "no_aphasia_or_control",
    1: "efferent_motor",
    2: "afferent_motor",
    3: "complex_motor",
    4: "dynamic",
    5: "acoustic_mnestic",
    6: "sensory",
    7: "semantic",
    8: "other",
}

APHASIA_METADATA_COLUMNS = [
    "aphasia_local_identifier",
    "aphasia_subject_id",
    "aphasia_date_of_birth",
    "aphasia_age_years",
    "aphasia_sex",
    "aphasia_education_years",
    "aphasia_education_level",
    "aphasia_stroke_date",
    "aphasia_stroked_hemisphere",
    "aphasia_number_of_strokes",
    "aphasia_time1_date",
    "aphasia_time2_date",
    "aphasia_time3_date",
    "aphasia_time4_date",
    "aphasia_time5_date",
    "aphasia_time6_date",
]

NORM_METADATA_COLUMNS = [
    "norm_subject_local_id",
    "norm_trial_order",
    "norm_rat_date",
    "norm_age_group",
    "norm_date_of_birth",
    "norm_sex",
    "norm_education",
    "norm_profession",
    "norm_residence",
    "norm_handedness",
    "norm_bilingualism",
    "norm_neurological_psychiatric_disorders",
    "norm_medications",
    "norm_hearing_vision_problems",
    "norm_comments",
]

TARGET_COLUMNS = [
    "target_group",
    "target_group_id",
    "target_aphasia_class_id",
    "target_aphasia_class_name",
    "target_aphasia_types_raw",
    "target_aphasia_severity",
    "target_dysarthria",
    "target_dysarthria_severity",
]

OUTPUT_COLUMNS = [
    "audio",
    "subject",
    "source_audio",
    "audio_stem",
    "recording_session",
    "speech_task",
    "recording_date",
    "sample_rate_hz",
    "channels",
    "num_frames",
    "duration_seconds",
    "metadata_source_sheet",
    "metadata_source_row",
    "metadata_match_method",
    "metadata_audio_reference",
    "metadata_audio_reference_column",
    *APHASIA_METADATA_COLUMNS,
    *NORM_METADATA_COLUMNS,
    *TARGET_COLUMNS,
]


@dataclass(frozen=True)
class AudioName:
    group_code: str
    raw_subject_id: str
    subject_key: str
    canonical_subject: str
    session: int
    task: str


@dataclass
class MetadataRecord:
    group_code: str
    source_sheet: str
    source_row: int
    subject_key: str
    metadata: dict[str, str]
    targets: dict[str, str]
    references: dict[str, str]


def is_missing(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, float) and math.isnan(value):
        return True
    return str(value).strip().casefold() in MISSING_MARKERS


def serialize_value(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, datetime):
        return value.date().isoformat() if value.time().isoformat() == "00:00:00" else value.isoformat()
    if isinstance(value, date):
        return value.isoformat()
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value).strip()


def normalize_subject_id(value: Any) -> str:
    text = serialize_value(value)
    if not text:
        return ""
    if re.fullmatch(r"\d+(?:\.0+)?", text):
        return str(int(float(text)))
    numbered_local_id = re.match(r"^0*(\d+)-", text)
    if numbered_local_id:
        return str(int(numbered_local_id.group(1)))
    return text.casefold()


def display_subject_id(value: str) -> str:
    key = normalize_subject_id(value)
    return key if key.isdigit() else value.strip()


def parse_audio_name(stem: str) -> AudioName:
    match = re.fullmatch(
        r"(?P<group>[AN])-(?P<subject>.+?)-RAT-(?P<session>\d+)-(?P<task>bike|robb(?:\(\d+\))?)",
        stem,
        flags=re.IGNORECASE,
    )
    if not match:
        raise ValueError(f"Unsupported audio filename: {stem}")

    group_code = match.group("group").upper()
    raw_subject_id = match.group("subject")
    subject_key = normalize_subject_id(raw_subject_id)
    task_token = match.group("task").casefold()
    task = "bike" if task_token == "bike" else "robbery"
    return AudioName(
        group_code=group_code,
        raw_subject_id=raw_subject_id,
        subject_key=subject_key,
        canonical_subject=f"{group_code}-{display_subject_id(raw_subject_id)}",
        session=int(match.group("session")),
        task=task,
    )


def parse_int_target(value: Any, minimum: int, maximum: int) -> str:
    if is_missing(value):
        return ""
    match = re.match(r"^\s*(\d+)(?:\.0+)?(?:\D.*)?$", str(value))
    if not match:
        return ""
    result = int(match.group(1))
    return str(result) if minimum <= result <= maximum else ""


def padded(row: Iterable[Any], size: int) -> list[Any]:
    values = list(row)
    return values + [None] * max(0, size - len(values))


def patient_record(row: Iterable[Any], row_number: int, sheet_name: str) -> MetadataRecord | None:
    values = padded(row, 34)
    if is_missing(values[1]):
        return None

    metadata = dict.fromkeys(APHASIA_METADATA_COLUMNS, "")
    metadata.update(
        {
            "aphasia_local_identifier": serialize_value(values[0]),
            "aphasia_subject_id": serialize_value(values[1]),
            "aphasia_date_of_birth": serialize_value(values[2]),
            "aphasia_age_years": serialize_value(values[3]),
            "aphasia_sex": serialize_value(values[4]),
            "aphasia_education_years": serialize_value(values[5]),
            "aphasia_education_level": serialize_value(values[6]),
            "aphasia_stroke_date": serialize_value(values[7]),
            "aphasia_stroked_hemisphere": serialize_value(values[8]),
            "aphasia_number_of_strokes": serialize_value(values[9]),
            **{
                f"aphasia_time{index + 1}_date": serialize_value(values[16 + index])
                for index in range(6)
            },
        }
    )

    aphasia_class = parse_int_target(values[13], 0, 8)
    targets = {
        "target_group": "aphasia",
        "target_group_id": "1",
        "target_aphasia_class_id": aphasia_class,
        "target_aphasia_class_name": TARGET_CLASS_NAMES.get(int(aphasia_class), "") if aphasia_class else "",
        "target_aphasia_types_raw": serialize_value(values[12]),
        "target_aphasia_severity": parse_int_target(values[11], 0, 7),
        "target_dysarthria": parse_int_target(values[14], 0, 1),
        "target_dysarthria_severity": parse_int_target(values[15], 0, 7),
    }

    references = {}
    for index, value in enumerate(values[22:34]):
        if not is_missing(value):
            visit = index // 2 + 1
            item = index % 2 + 1
            references[f"Time{visit}.{item}_file_name"] = serialize_value(value)

    return MetadataRecord(
        group_code="A",
        source_sheet=sheet_name,
        source_row=row_number,
        subject_key=normalize_subject_id(values[1]),
        metadata=metadata,
        targets=targets,
        references=references,
    )


def norm_record(row: Iterable[Any], row_number: int, sheet_name: str) -> MetadataRecord | None:
    values = padded(row, 17)
    if is_missing(values[0]):
        return None

    metadata = dict.fromkeys(NORM_METADATA_COLUMNS, "")
    metadata.update(
        {
            "norm_subject_local_id": serialize_value(values[0]),
            "norm_trial_order": serialize_value(values[1]),
            "norm_rat_date": serialize_value(values[2]),
            "norm_age_group": serialize_value(values[3]),
            "norm_date_of_birth": serialize_value(values[4]),
            "norm_sex": serialize_value(values[5]),
            "norm_education": serialize_value(values[6]),
            "norm_profession": serialize_value(values[7]),
            "norm_residence": serialize_value(values[8]),
            "norm_handedness": serialize_value(values[9]),
            "norm_bilingualism": serialize_value(values[10]),
            "norm_neurological_psychiatric_disorders": serialize_value(values[11]),
            "norm_medications": serialize_value(values[12]),
            "norm_hearing_vision_problems": serialize_value(values[13]),
            "norm_comments": serialize_value(values[14]),
        }
    )
    targets = {
        "target_group": "normal",
        "target_group_id": "0",
        "target_aphasia_class_id": "0",
        "target_aphasia_class_name": TARGET_CLASS_NAMES[0],
        "target_aphasia_types_raw": "",
        "target_aphasia_severity": "0",
        "target_dysarthria": "0",
        "target_dysarthria_severity": "0",
    }
    references = {}
    if not is_missing(values[15]):
        references["bike_file_name"] = serialize_value(values[15])
    if not is_missing(values[16]):
        references["robbery_file_name"] = serialize_value(values[16])

    return MetadataRecord(
        group_code="N",
        source_sheet=sheet_name,
        source_row=row_number,
        subject_key=normalize_subject_id(values[0]),
        metadata=metadata,
        targets=targets,
        references=references,
    )


def load_metadata(workbook_path: Path) -> tuple[list[MetadataRecord], dict[str, Any]]:
    workbook = load_workbook(workbook_path, data_only=True, read_only=True)
    required_sheets = {"пациенты", "норма"}
    missing_sheets = required_sheets - set(workbook.sheetnames)
    if missing_sheets:
        raise ValueError(f"Workbook is missing sheets: {sorted(missing_sheets)}")

    patient_rows = list(workbook["пациенты"].iter_rows(min_row=2, values_only=True))
    norm_rows = list(workbook["норма"].iter_rows(min_row=2, values_only=True))
    aphasia_source_rows = sum(
        len(row) > 10 and serialize_value(row[10]).upper() == "A" for row in patient_rows
    )
    normal_source_rows = sum(not is_missing(row[0] if row else None) for row in norm_rows)

    patients = [
        record
        for row_number, row in enumerate(patient_rows, start=2)
        if (record := patient_record(row, row_number, "пациенты")) is not None
    ]
    norms = [
        record
        for row_number, row in enumerate(norm_rows, start=2)
        if (record := norm_record(row, row_number, "норма")) is not None
    ]
    records = [*patients, *norms]

    duplicate_subjects = [
        f"{group}-{subject}"
        for (group, subject), count in collections.Counter(
            (record.group_code, record.subject_key) for record in records
        ).items()
        if count > 1
    ]
    if duplicate_subjects:
        raise ValueError(f"Duplicate subject rows in workbook: {duplicate_subjects}")

    references = [value for record in records for value in record.references.values()]
    report = {
        "workbook_sheets": workbook.sheetnames,
        "aphasia_source_rows": aphasia_source_rows,
        "aphasia_linkable_metadata_records": len(patients),
        "aphasia_rows_without_subject_id": aphasia_source_rows - len(patients),
        "normal_source_rows": normal_source_rows,
        "normal_linkable_metadata_records": len(norms),
        "audio_references": len(references),
        "unique_audio_references": len(set(references)),
    }
    workbook.close()
    return records, report


def index_metadata(records: list[MetadataRecord]) -> tuple[dict[tuple[str, str], MetadataRecord], dict[str, list[tuple[MetadataRecord, str, str]]]]:
    by_subject = {(record.group_code, record.subject_key): record for record in records}
    by_reference: dict[str, list[tuple[MetadataRecord, str, str]]] = collections.defaultdict(list)
    for record in records:
        for column, reference in record.references.items():
            by_reference[reference].append((record, column, reference))
    return by_subject, by_reference


def find_metadata(
    stem: str,
    audio_name: AudioName,
    by_subject: dict[tuple[str, str], MetadataRecord],
    by_reference: dict[str, list[tuple[MetadataRecord, str, str]]],
) -> tuple[MetadataRecord | None, str, str, str]:
    direct = by_reference.get(stem, [])
    if len(direct) == 1:
        record, column, reference = direct[0]
        return record, "audio_reference", reference, column

    deduplicated_stem = re.sub(r"\(\d+\)$", "", stem)
    normalized = by_reference.get(deduplicated_stem, [])
    if len(normalized) == 1:
        record, column, reference = normalized[0]
        return record, "audio_reference_normalized", reference, column

    record = by_subject.get((audio_name.group_code, audio_name.subject_key))
    if record is not None:
        return record, "subject_id", "", ""
    return None, "unmatched", "", ""


def wav_info(path: Path) -> dict[str, int | float]:
    with wave.open(str(path), "rb") as handle:
        channels = handle.getnchannels()
        sample_rate = handle.getframerate()
        frames = handle.getnframes()
        sample_width = handle.getsampwidth()
        if handle.getcomptype() != "NONE":
            raise ValueError(f"Compressed WAV is not supported: {path}")
        if frames <= 0:
            raise ValueError(f"WAV has no frames: {path}")
        if sample_width != 2:
            raise ValueError(f"Expected 16-bit PCM WAV, found {sample_width * 8}-bit: {path}")
    return {
        "sample_rate_hz": sample_rate,
        "channels": channels,
        "num_frames": frames,
        "duration_seconds": round(frames / sample_rate, 6),
    }


def valid_output_wav(path: Path, sample_rate: int) -> bool:
    try:
        info = wav_info(path)
        return info["sample_rate_hz"] == sample_rate and info["channels"] == 1
    except (OSError, EOFError, wave.Error, ValueError):
        return False


def convert_audio(
    source: Path,
    destination: Path,
    ffmpeg: str,
    sample_rate: int,
    overwrite: bool,
) -> tuple[str, Path, str]:
    if not overwrite and valid_output_wav(destination, sample_rate):
        return "reused", destination, ""

    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(".tmp.wav")
    temporary.unlink(missing_ok=True)
    command = [
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-nostdin",
        "-y",
        "-i",
        str(source),
        "-vn",
        "-ac",
        "1",
        "-ar",
        str(sample_rate),
        "-c:a",
        "pcm_s16le",
        str(temporary),
    ]
    completed = subprocess.run(command, capture_output=True, text=True, check=False)
    if completed.returncode != 0:
        temporary.unlink(missing_ok=True)
        return "failed", destination, completed.stderr.strip()
    os.replace(temporary, destination)
    if not valid_output_wav(destination, sample_rate):
        destination.unlink(missing_ok=True)
        return "failed", destination, "Converted WAV failed format validation"
    return "converted", destination, ""


def collect_audio(raw_dir: Path) -> list[Path]:
    audio_root = raw_dir / "AudioData"
    paths = sorted(audio_root.rglob("*.3gp"), key=lambda path: path.name.casefold())
    if not paths:
        raise FileNotFoundError(f"No .3gp audio files found below {audio_root}")
    duplicate_stems = [stem for stem, count in collections.Counter(path.stem for path in paths).items() if count > 1]
    if duplicate_stems:
        raise ValueError(f"Duplicate audio stems would overwrite outputs: {duplicate_stems}")
    return paths


def build_row(
    source: Path,
    wav_path: Path,
    raw_dir: Path,
    output_dir: Path,
    by_subject: dict[tuple[str, str], MetadataRecord],
    by_reference: dict[str, list[tuple[MetadataRecord, str, str]]],
) -> dict[str, str | int | float]:
    parsed = parse_audio_name(source.stem)
    record, method, reference, reference_column = find_metadata(
        source.stem, parsed, by_subject, by_reference
    )
    info = wav_info(wav_path)

    row: dict[str, str | int | float] = dict.fromkeys(OUTPUT_COLUMNS, "")
    row.update(
        {
            "audio": wav_path.relative_to(output_dir).as_posix(),
            "subject": parsed.canonical_subject,
            "source_audio": source.relative_to(raw_dir).as_posix(),
            "audio_stem": source.stem,
            "recording_session": parsed.session,
            "speech_task": parsed.task,
            **info,
            "metadata_match_method": method,
            "metadata_audio_reference": reference,
            "metadata_audio_reference_column": reference_column,
        }
    )

    if record is None:
        row.update(
            {
                "target_group": "aphasia" if parsed.group_code == "A" else "normal",
                "target_group_id": "1" if parsed.group_code == "A" else "0",
                "target_aphasia_class_id": "" if parsed.group_code == "A" else "0",
                "target_aphasia_class_name": "" if parsed.group_code == "A" else TARGET_CLASS_NAMES[0],
                "target_aphasia_severity": "" if parsed.group_code == "A" else "0",
                "target_dysarthria": "" if parsed.group_code == "A" else "0",
                "target_dysarthria_severity": "" if parsed.group_code == "A" else "0",
            }
        )
        return row

    row.update(record.metadata)
    row.update(record.targets)
    row.update(
        {
            "metadata_source_sheet": record.source_sheet,
            "metadata_source_row": record.source_row,
        }
    )
    if parsed.group_code == "A":
        row["recording_date"] = record.metadata.get(
            f"aphasia_time{parsed.session}_date", ""
        )
    else:
        row["recording_date"] = record.metadata.get("norm_rat_date", "")
    return row


def write_manifest(rows: list[dict[str, Any]], path: Path) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=OUTPUT_COLUMNS, extrasaction="raise", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create a unified demographic CSV and 16 kHz mono WAV corpus."
    )
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--sample-rate", type=int, default=16_000)
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    parser.add_argument("--ffmpeg", default="ffmpeg")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    raw_dir = args.raw_dir.resolve()
    output_dir = args.output_dir.resolve()
    workbook_path = raw_dir / "DemographicData.xlsx"
    if not workbook_path.is_file():
        raise FileNotFoundError(f"Workbook not found: {workbook_path}")
    if args.sample_rate <= 0:
        raise ValueError("--sample-rate must be positive")
    if args.workers <= 0:
        raise ValueError("--workers must be positive")

    ffmpeg = shutil.which(args.ffmpeg) if Path(args.ffmpeg).name == args.ffmpeg else args.ffmpeg
    if not ffmpeg or not Path(ffmpeg).is_file():
        raise FileNotFoundError(f"ffmpeg executable not found: {args.ffmpeg}")

    records, workbook_report = load_metadata(workbook_path)
    by_subject, by_reference = index_metadata(records)
    source_audio = collect_audio(raw_dir)
    audio_dir = output_dir / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)

    conversion_results: dict[Path, tuple[str, Path, str]] = {}
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {
            executor.submit(
                convert_audio,
                source,
                audio_dir / f"{source.stem}.wav",
                str(ffmpeg),
                args.sample_rate,
                args.overwrite,
            ): source
            for source in source_audio
        }
        for future in as_completed(futures):
            source = futures[future]
            conversion_results[source] = future.result()

    failures = [
        {"source": str(source), "error": result[2]}
        for source, result in conversion_results.items()
        if result[0] == "failed"
    ]
    if failures:
        failure_report = output_dir / "preprocessing_failures.json"
        failure_report.write_text(json.dumps(failures, ensure_ascii=False, indent=2), encoding="utf-8")
        raise RuntimeError(f"{len(failures)} audio conversions failed; see {failure_report}")

    rows = [
        build_row(
            source,
            conversion_results[source][1],
            raw_dir,
            output_dir,
            by_subject,
            by_reference,
        )
        for source in source_audio
    ]
    rows.sort(key=lambda row: str(row["audio"]).casefold())
    manifest_path = output_dir / "metadata.csv"
    write_manifest(rows, manifest_path)

    match_counts = collections.Counter(str(row["metadata_match_method"]) for row in rows)
    class_counts = collections.Counter(
        str(row["target_aphasia_class_id"]) or "missing" for row in rows
    )
    source_reference_set = set(by_reference)
    actual_stems = {path.stem for path in source_audio}
    report = {
        "raw_dir": str(raw_dir),
        "output_dir": str(output_dir),
        "workbook": str(workbook_path),
        **workbook_report,
        "raw_audio_files": len(source_audio),
        "manifest_rows": len(rows),
        "subjects": len({str(row["subject"]) for row in rows}),
        "audio_format": {
            "container": "wav",
            "codec": "pcm_s16le",
            "sample_rate_hz": args.sample_rate,
            "channels": 1,
        },
        "conversion_status": dict(sorted(collections.Counter(result[0] for result in conversion_results.values()).items())),
        "metadata_match_status": dict(sorted(match_counts.items())),
        "unmatched_subjects": sorted(
            {str(row["subject"]) for row in rows if row["metadata_match_method"] == "unmatched"}
        ),
        "target_aphasia_class_distribution_by_recording": dict(sorted(class_counts.items())),
        "recordings_missing_multiclass_target": class_counts.get("missing", 0),
        "subjects_missing_multiclass_target": len(
            {str(row["subject"]) for row in rows if not row["target_aphasia_class_id"]}
        ),
        "subjects_missing_multiclass_target_ids": sorted(
            {str(row["subject"]) for row in rows if not row["target_aphasia_class_id"]}
        ),
        "source_quality": {
            "workbook_references_without_exact_audio": len(source_reference_set - actual_stems),
            "audio_without_exact_workbook_reference": len(actual_stems - source_reference_set),
        },
    }
    report_path = output_dir / "preprocessing_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
