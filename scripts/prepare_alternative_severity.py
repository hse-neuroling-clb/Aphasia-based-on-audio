#!/usr/bin/env python3
"""Attach aphasia and dysarthria severity labels to processed audio."""

from __future__ import annotations

import argparse
import collections
import csv
import hashlib
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

from openpyxl import load_workbook


ROOT = Path(__file__).resolve().parents[1]
CODING_VERSION = "new_coding_v2"
PATIENT_SHEET = "пациенты_revised"
NORM_SHEET = "норма"
FORBIDDEN_TOKEN = "пациенты_DO_NOT_USE_THIS"
DEFAULT_WORKBOOK = (
    ROOT
    / "AphasiaVoice-20260716T092514Z-1-001"
    / "AphasiaVoice"
    / "DemographicData_new_coding.xlsx"
)
DEFAULT_SOURCE_METADATA = ROOT / "data" / "processed" / "metadata.csv"
DEFAULT_OUTPUT = (
    ROOT / "data" / "codings" / CODING_VERSION / "severity" / "metadata.csv"
)
MISSING_MARKERS = {"", "na", "n/a", "none", "null", "nan"}

TARGET_COLUMNS = (
    "target_v2_aphasia_presence",
    "target_v2_dysarthria_presence",
    "target_v2_diagnosis_stratum",
    "target_v2_aphasia_severity_teacher",
    "target_v2_dysarthria_severity_teacher",
    "target_v2_s1_aphasia_severity",
    "target_v2_s6_dysarthria_severity",
    "target_v2_s6_minus1_dysarthria_severity",
    "target_v2_s2_aphasia_severity",
    "target_v2_s2_minus1_aphasia_severity",
    "target_v2_s4_stratum",
    "target_v2_s4_aphasia_severity",
    "target_v2_s4_dysarthria_severity",
    "target_v2_s5_stratum",
    "target_v2_s5_aphasia_severity",
    "target_v2_s5_dysarthria_severity",
    "target_v2_s5_minus1_stratum",
    "target_v2_s5_minus1_aphasia_severity",
    "target_v2_s5_minus1_dysarthria_severity",
)
NEW_COLUMNS = (
    "coding_version",
    "coding_workbook_sha256",
    "severity_v2_match_method",
    "severity_v2_source_sheet",
    "severity_v2_source_row",
    "severity_v2_patient_norm",
    "severity_v2_disorder_type_raw",
    "severity_v2_disorder_flag",
    "severity_v2_aphasia_presence",
    "severity_v2_dysarthria_presence",
    "severity_v2_aphasia_severity_raw",
    "severity_v2_dysarthria_severity_raw",
    *TARGET_COLUMNS,
)


def is_missing(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, float) and math.isnan(value):
        return True
    return str(value).strip().casefold() in MISSING_MARKERS


def serialize(value: Any) -> str:
    if is_missing(value):
        return ""
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value).strip()


def parse_int(
    value: Any, minimum: int, maximum: int, field: str, row: int
) -> int | None:
    if is_missing(value):
        return None
    match = re.fullmatch(r"(\d+)(?:\.0+)?", str(value).strip())
    if not match:
        raise ValueError(f"Invalid {field} value {value!r} at {PATIENT_SHEET}!row {row}")
    result = int(match.group(1))
    if result not in range(minimum, maximum + 1):
        raise ValueError(
            f"{field} must be in [{minimum}, {maximum}], got {result} at "
            f"{PATIENT_SHEET}!row {row}"
        )
    return result


def normalize_subject(value: Any) -> str:
    text = serialize(value)
    if re.fullmatch(r"\d+(?:\.0+)?", text):
        return str(int(float(text)))
    match = re.match(r"^[AN]-0*(\d+)(?:-|$)", text, flags=re.IGNORECASE)
    if match:
        return str(int(match.group(1)))
    match = re.match(r"^0*(\d+)-", text)
    if match:
        return str(int(match.group(1)))
    return text.casefold()


def contains_forbidden_token(value: str | Path) -> bool:
    return FORBIDDEN_TOKEN.casefold() in str(value).replace("\\", "/").casefold()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while block := handle.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def _header_index(headers: Iterable[Any], prefix: str) -> int:
    matches = [
        index
        for index, value in enumerate(headers)
        if serialize(value).casefold().startswith(prefix.casefold())
    ]
    if len(matches) != 1:
        raise ValueError(
            f"Expected one {PATIENT_SHEET} column starting with {prefix!r}, found {matches}"
        )
    return matches[0]


@dataclass(frozen=True)
class RevisedPatient:
    subject_key: str
    source_row: int
    patient_norm: str
    disorder_type: int | None
    disorder_flag: int
    aphasia_presence: int
    dysarthria_presence: int
    aphasia_severity: int | None
    dysarthria_severity: int | None
    references: tuple[str, ...]

    @property
    def no_disorders(self) -> bool:
        return self.disorder_flag == 0


def load_revised_coding(
    workbook_path: Path,
) -> tuple[list[RevisedPatient], set[str], list[dict[str, Any]]]:
    if contains_forbidden_token(workbook_path):
        raise ValueError(f"Refusing forbidden workbook path: {workbook_path}")
    workbook = load_workbook(workbook_path, read_only=True, data_only=True)
    try:
        missing_sheets = {PATIENT_SHEET, NORM_SHEET} - set(workbook.sheetnames)
        if missing_sheets:
            raise ValueError(f"Workbook is missing required sheets: {sorted(missing_sheets)}")

        sheet = workbook[PATIENT_SHEET]
        rows = sheet.iter_rows(values_only=True)
        headers = next(rows)
        subject_index = _header_index(headers, "Subj_ID")
        patient_norm_index = _header_index(headers, "Patient/Norm")
        disorder_type_index = _header_index(
            headers, "Speech/Language disorder\n0 - aphasia"
        )
        disorder_flag_index = _header_index(
            headers, "Speech/Language disorder\n1 - disorder"
        )
        aphasia_severity_index = _header_index(
            headers, "Aphasia_Severity_Three_classes"
        )
        dysarthria_severity_index = _header_index(
            headers, "Dysarthria_Severity_Three_classes"
        )
        dysarthria_flag_index = _header_index(headers, "Dysarthria (1/0)")
        reference_indices = [
            index
            for index, value in enumerate(headers)
            if serialize(value).casefold().endswith("_file_name")
        ]
        if not reference_indices:
            raise ValueError(f"{PATIENT_SHEET} has no *_file_name columns")

        patients: list[RevisedPatient] = []
        missing_positive_severity: list[dict[str, Any]] = []
        for row_number, row in enumerate(rows, start=2):
            subject_key = normalize_subject(row[subject_index])
            if not subject_key:
                continue
            disorder_type = parse_int(
                row[disorder_type_index], 0, 2, "disorder type", row_number
            )
            disorder_flag = parse_int(
                row[disorder_flag_index], 0, 1, "disorder flag", row_number
            )
            dysarthria_flag = parse_int(
                row[dysarthria_flag_index], 0, 1, "dysarthria flag", row_number
            )
            aphasia_severity = parse_int(
                row[aphasia_severity_index], 0, 2, "aphasia severity", row_number
            )
            dysarthria_severity = parse_int(
                row[dysarthria_severity_index], 0, 2, "dysarthria severity", row_number
            )
            if disorder_flag is None or dysarthria_flag is None:
                raise ValueError(
                    f"Diagnosis flags must be labelled at {PATIENT_SHEET}!row {row_number}"
                )
            aphasia_presence = int(disorder_type in {0, 1})
            dysarthria_presence = int(disorder_type in {1, 2})
            if disorder_flag != int(disorder_type is not None):
                raise ValueError(
                    f"Disorder type/flag mismatch at {PATIENT_SHEET}!row {row_number}"
                )
            if dysarthria_flag != dysarthria_presence:
                raise ValueError(
                    f"Dysarthria type/flag mismatch at {PATIENT_SHEET}!row {row_number}"
                )
            if aphasia_presence and aphasia_severity is None:
                raise ValueError(
                    f"Aphasia-positive row lacks aphasia severity at "
                    f"{PATIENT_SHEET}!row {row_number}"
                )
            if not aphasia_presence and aphasia_severity is not None:
                raise ValueError(
                    f"Aphasia-negative row has aphasia severity at "
                    f"{PATIENT_SHEET}!row {row_number}"
                )
            if not dysarthria_presence and dysarthria_severity is not None:
                raise ValueError(
                    f"Dysarthria-negative row has dysarthria severity at "
                    f"{PATIENT_SHEET}!row {row_number}"
                )
            if dysarthria_presence and dysarthria_severity is None:
                missing_positive_severity.append(
                    {
                        "subject": subject_key,
                        "source_row": row_number,
                        "head": "dysarthria_severity",
                        "policy": "diagnosis retained; severity loss/metrics masked",
                    }
                )
            references = tuple(
                serialize(row[index])
                for index in reference_indices
                if not is_missing(row[index])
                and not contains_forbidden_token(serialize(row[index]))
            )
            patients.append(
                RevisedPatient(
                    subject_key=subject_key,
                    source_row=row_number,
                    patient_norm=serialize(row[patient_norm_index]),
                    disorder_type=disorder_type,
                    disorder_flag=disorder_flag,
                    aphasia_presence=aphasia_presence,
                    dysarthria_presence=dysarthria_presence,
                    aphasia_severity=aphasia_severity,
                    dysarthria_severity=dysarthria_severity,
                    references=references,
                )
            )

        norm_sheet = workbook[NORM_SHEET]
        norm_rows = norm_sheet.iter_rows(values_only=True)
        norm_headers = next(norm_rows)
        norm_reference_indices = [
            index
            for index, value in enumerate(norm_headers)
            if serialize(value).casefold().endswith("_file_name")
        ]
        normal_references = {
            serialize(row[index]).casefold()
            for row in norm_rows
            for index in norm_reference_indices
            if not is_missing(row[index])
            and not contains_forbidden_token(serialize(row[index]))
        }
    finally:
        workbook.close()

    counts = collections.Counter(patient.subject_key for patient in patients)
    duplicates = sorted(subject for subject, count in counts.items() if count > 1)
    if duplicates:
        raise ValueError(f"Duplicate revised patient subjects: {duplicates}")
    return patients, normal_references, missing_positive_severity


def _targets(record: RevisedPatient | None, normal_audio: bool) -> dict[str, str]:
    output = dict.fromkeys(TARGET_COLUMNS, "")
    if normal_audio or (record is not None and record.no_disorders):
        output.update(
            {
                "target_v2_aphasia_presence": "0",
                "target_v2_dysarthria_presence": "0",
                "target_v2_diagnosis_stratum": "0",
                "target_v2_s2_aphasia_severity": "0",
                "target_v2_s2_minus1_aphasia_severity": "0",
                "target_v2_s6_minus1_dysarthria_severity": "0",
                "target_v2_s5_stratum": "0",
                "target_v2_s5_aphasia_severity": "0",
                "target_v2_s5_dysarthria_severity": "0",
                "target_v2_s5_minus1_stratum": "0",
                "target_v2_s5_minus1_aphasia_severity": "0",
                "target_v2_s5_minus1_dysarthria_severity": "0",
            }
        )
        return output
    if record is None:
        return output

    aphasia = record.aphasia_presence
    dysarthria = record.dysarthria_presence
    diagnosis_stratum = 1 if (aphasia, dysarthria) == (1, 0) else (
        2 if (aphasia, dysarthria) == (1, 1) else 3
    )
    output.update(
        {
            "target_v2_aphasia_presence": str(aphasia),
            "target_v2_dysarthria_presence": str(dysarthria),
            "target_v2_diagnosis_stratum": str(diagnosis_stratum),
            "target_v2_aphasia_severity_teacher": serialize(record.aphasia_severity),
            "target_v2_dysarthria_severity_teacher": serialize(record.dysarthria_severity),
            "target_v2_s4_stratum": str(diagnosis_stratum - 1),
            "target_v2_s5_stratum": str(diagnosis_stratum),
            "target_v2_s5_minus1_stratum": str(diagnosis_stratum),
        }
    )
    if aphasia:
        assert record.aphasia_severity is not None
        output["target_v2_s1_aphasia_severity"] = str(record.aphasia_severity)
        output["target_v2_s2_aphasia_severity"] = str(record.aphasia_severity + 1)
        output["target_v2_s2_minus1_aphasia_severity"] = str(
            record.aphasia_severity + 1
        )
        output["target_v2_s4_aphasia_severity"] = str(record.aphasia_severity + 1)
        output["target_v2_s5_aphasia_severity"] = str(record.aphasia_severity + 2)
        output["target_v2_s5_minus1_aphasia_severity"] = str(
            record.aphasia_severity + 1
        )
    else:
        output["target_v2_s4_aphasia_severity"] = "0"
        output["target_v2_s5_aphasia_severity"] = "1"
        output["target_v2_s2_minus1_aphasia_severity"] = "0"
        output["target_v2_s5_minus1_aphasia_severity"] = "0"
    if dysarthria:
        if record.dysarthria_severity is not None:
            output["target_v2_s6_dysarthria_severity"] = str(
                record.dysarthria_severity
            )
            output["target_v2_s6_minus1_dysarthria_severity"] = str(
                record.dysarthria_severity + 1
            )
            output["target_v2_s4_dysarthria_severity"] = str(
                record.dysarthria_severity + 1
            )
            output["target_v2_s5_dysarthria_severity"] = str(
                record.dysarthria_severity + 2
            )
            output["target_v2_s5_minus1_dysarthria_severity"] = str(
                record.dysarthria_severity + 1
            )
    else:
        output["target_v2_s6_minus1_dysarthria_severity"] = "0"
        output["target_v2_s4_dysarthria_severity"] = "0"
        output["target_v2_s5_dysarthria_severity"] = "1"
        output["target_v2_s5_minus1_dysarthria_severity"] = "0"
    return output


def attach_new_coding(
    source_rows: list[dict[str, str]],
    patients: Iterable[RevisedPatient],
    normal_references: set[str],
    workbook_hash: str,
    missing_positive_severity: list[dict[str, Any]] | None = None,
) -> tuple[list[dict[str, str]], dict[str, Any]]:
    patients = list(patients)
    by_subject = {patient.subject_key: patient for patient in patients}
    by_reference: dict[str, RevisedPatient] = {}
    for patient in patients:
        for reference in patient.references:
            previous = by_reference.setdefault(reference.casefold(), patient)
            if previous != patient:
                raise ValueError(f"Duplicate revised audio reference: {reference}")

    output: list[dict[str, str]] = []
    match_counts: collections.Counter[str] = collections.Counter()
    matched_patient_subjects: set[str] = set()
    skipped_forbidden = 0
    for source in source_rows:
        if contains_forbidden_token(source.get("audio", "")) or contains_forbidden_token(
            source.get("audio_stem", "")
        ):
            skipped_forbidden += 1
            continue
        row = dict(source)
        row.update(dict.fromkeys(NEW_COLUMNS, ""))
        row["coding_version"] = CODING_VERSION
        row["coding_workbook_sha256"] = workbook_hash
        subject = source.get("subject", "").strip()
        stem = source.get("audio_stem", "").strip().casefold()
        normal_audio = stem in normal_references or subject.upper().startswith("N-")
        patient = None if normal_audio else by_reference.get(stem)
        match_method = "normal_reference" if stem in normal_references else (
            "normal_subject" if normal_audio else "unmatched"
        )
        if patient is not None:
            match_method = "audio_reference"
        elif not normal_audio:
            patient = by_subject.get(normalize_subject(subject))
            if patient is not None:
                match_method = "subject_id"
        if patient is not None:
            matched_patient_subjects.add(patient.subject_key)
        match_counts[match_method] += 1
        row["severity_v2_match_method"] = match_method
        row["severity_v2_source_sheet"] = NORM_SHEET if normal_audio else (
            PATIENT_SHEET if patient is not None else ""
        )
        if patient is not None:
            row.update(
                {
                    "severity_v2_source_row": str(patient.source_row),
                    "severity_v2_patient_norm": patient.patient_norm,
                    "severity_v2_disorder_type_raw": serialize(patient.disorder_type),
                    "severity_v2_disorder_flag": str(patient.disorder_flag),
                    "severity_v2_aphasia_presence": str(patient.aphasia_presence),
                    "severity_v2_dysarthria_presence": str(
                        patient.dysarthria_presence
                    ),
                    "severity_v2_aphasia_severity_raw": serialize(
                        patient.aphasia_severity
                    ),
                    "severity_v2_dysarthria_severity_raw": serialize(
                        patient.dysarthria_severity
                    ),
                }
            )
        elif normal_audio:
            row.update(
                {
                    "severity_v2_patient_norm": "Norm",
                    "severity_v2_disorder_flag": "0",
                    "severity_v2_aphasia_presence": "0",
                    "severity_v2_dysarthria_presence": "0",
                }
            )
        row.update(_targets(patient, normal_audio))
        output.append(row)

    recording_distributions = {
        column: dict(
            sorted(collections.Counter(row[column] or "<MISSING>" for row in output).items())
        )
        for column in TARGET_COLUMNS
    }
    report = {
        "coding_version": CODING_VERSION,
        "workbook_sha256": workbook_hash,
        "selected_workbook_sheets": [PATIENT_SHEET, NORM_SHEET],
        "forbidden_sheet_policy": f"{FORBIDDEN_TOKEN} is never read or used",
        "source_recordings": len(source_rows),
        "output_recordings": len(output),
        "source_rows_skipped_forbidden_path": skipped_forbidden,
        "revised_patient_rows": len(patients),
        "matched_revised_patient_participants": len(matched_patient_subjects),
        "revised_patient_participants_without_audio": len(patients)
        - len(matched_patient_subjects),
        "recording_match_methods": dict(sorted(match_counts.items())),
        "positive_diagnoses_missing_severity": missing_positive_severity or [],
        "recording_target_distributions": recording_distributions,
        "semantic_class_policy": {
            "missing_label": "blank and masked from loss/metrics",
            "s4_other_disorder_only": "internal class 0, semantic value -1",
            "s5_no_disorders": "internal class 0",
            "s5_other_disorder_only": "internal class 1, semantic value -1",
            "minus1_absence_regime": (
                "internal class 0, semantic value -1, for every participant "
                "negative for the corresponding diagnosis"
            ),
        },
    }
    return output, report


def prepare(workbook: Path, source_metadata: Path, output: Path) -> dict[str, Any]:
    workbook = Path(workbook)
    source_metadata = Path(source_metadata)
    output = Path(output)
    patients, normal_references, missing_positive_severity = load_revised_coding(
        workbook
    )
    with source_metadata.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        source_columns = tuple(reader.fieldnames or ())
        missing = {"audio", "audio_stem", "subject"} - set(source_columns)
        if missing:
            raise ValueError(f"Source metadata is missing columns: {sorted(missing)}")
        source_rows = list(reader)
    overlap = set(source_columns).intersection(NEW_COLUMNS)
    if overlap:
        raise ValueError(f"Source metadata already has v2 columns: {sorted(overlap)}")

    rows, report = attach_new_coding(
        source_rows,
        patients,
        normal_references,
        file_sha256(workbook),
        missing_positive_severity,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=(*source_columns, *NEW_COLUMNS), lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(rows)
    report.update(
        {
            "workbook": str(workbook.resolve()),
            "source_metadata": str(source_metadata.resolve()),
            "output_metadata": str(output.resolve()),
        }
    )
    output.with_name("preprocessing_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workbook", type=Path, default=DEFAULT_WORKBOOK)
    parser.add_argument("--source-metadata", type=Path, default=DEFAULT_SOURCE_METADATA)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    report = prepare(args.workbook, args.source_metadata, args.output)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
