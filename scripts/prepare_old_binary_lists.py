"""Reproduce the legacy-list cleaning: exclude confirmed dysarthria-only errors."""
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def main():
    folder = ROOT / "OLD"
    errors = read(ROOT / "report/old_binary_split_audit/confirmed_label_errors.csv")
    if not all(r["old_label"] == "1" and r["revised_aphasia_label"] == "0"
               and r["revised_dysarthria_label"] == "1" and r["diagnosis"] == "dysarthria_only" for r in errors):
        raise ValueError("Audit contains errors other than the intended dysarthria-only exclusions")
    names = {r["file_name"] for r in errors}
    rows = []
    for split in ("train", "val", "test"):
        paths = list(folder.glob(f"{split}_filenames*.csv"))
        if len(paths) != 1:
            raise ValueError(f"Expected one {split} input list")
        rows.extend(dict(file_name=r["file_name"], label=r["label"], split=split) for r in read(paths[0]))
    if len({r["file_name"] for r in rows}) != len(rows):
        raise ValueError("Repeated recording in old split lists")
    excluded = [r for r in rows if r["file_name"] in names]
    if {(r["file_name"], r["split"]) for r in excluded} != {(r["file_name"], r["split"]) for r in errors}:
        raise ValueError("Audit exclusions do not match input lists")
    if any(r["label"] != "1" for r in excluded):
        raise ValueError("Dysarthria-only exclusions must have old label 1")
    output = folder / "PROCESSED"
    output.mkdir(exist_ok=True)
    for filename, selected in (("all_audio.csv", [r for r in rows if r["file_name"] not in names]),
                               ("mislabeled_dysarthria_only.csv", excluded)):
        with (output / filename).open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=["file_name", "label", "split"])
            writer.writeheader()
            writer.writerows(selected)
        print(f"{filename}: {len(selected)} recordings")


if __name__ == "__main__":
    main()
