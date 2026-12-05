"""Create exact-length audio derivatives and paired baseline lists on frozen CV folds."""
from __future__ import annotations

import argparse
import collections
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import sys
import wave

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.make_old_binary_folds import ROTATIONS, read_csv, stats, write_csv

SOURCE = ROOT / "OLD/PROCESSED/FOLDS"
OUTPUT = ROOT / "OLD/PROCESSED/DURATION_BIAS"
SAMPLE_RATE = 16000


def crop_start(source_frames, crop_frames, file_name, seed):
    """Stable uniform position; shared random fraction gives nested duration crops."""
    if crop_frames <= 0 or crop_frames > source_frames:
        raise ValueError("Crop must fit within the source recording")
    digest = hashlib.sha256(f"duration_bias_v1\0{seed}\0{file_name}".encode("utf-8")).digest()
    start = int.from_bytes(digest, "big") * (source_frames - crop_frames + 1) // (1 << 256)
    return start, digest.hex()


def read_pcm(path):
    with wave.open(str(path), "rb") as audio:
        if (audio.getnchannels(), audio.getsampwidth(), audio.getframerate(), audio.getcomptype()) != (1, 2, SAMPLE_RATE, "NONE"):
            raise ValueError(f"Expected mono/PCM16/16kHz audio: {path}")
        frames = audio.getnframes()
        pcm = audio.readframes(frames)
        if len(pcm) != frames * 2:
            raise ValueError(f"Truncated audio: {path}")
        return frames, pcm


def write_verified_crop(path, source_pcm, start, frames):
    expected = source_pcm[start * 2:(start + frames) * 2]
    if len(expected) != frames * 2:
        raise ValueError("Crop is out of bounds; padding is forbidden")
    if not path.exists():
        temporary = path.with_suffix(".partial.wav")
        with wave.open(str(temporary), "wb") as audio:
            audio.setnchannels(1)
            audio.setsampwidth(2)
            audio.setframerate(SAMPLE_RATE)
            audio.writeframes(expected)
        actual_frames, actual = read_pcm(temporary)
        if actual_frames != frames or actual != expected:
            raise ValueError(f"Crop verification failed: {temporary}")
        temporary.replace(path)
    actual_frames, actual = read_pcm(path)
    if actual_frames != frames or actual != expected:
        raise ValueError(f"Existing crop differs from the requested crop; refusing overwrite: {path}")
    return hashlib.sha256(actual).hexdigest()


def noise_proxy(pcm):
    samples = np.frombuffer(pcm, dtype="<i2").astype(np.float64) / 32768
    frames = samples[:len(samples) // 320 * 320].reshape(-1, 320)
    rms = np.sqrt(np.mean(frames ** 2, axis=1))
    return float(20 * np.log10(max(float(np.quantile(rms, .10)), 1 / 32768)))


def process_recording(row, durations, seed, output):
    name = row["file_name"]
    if Path(name).name != name:
        raise ValueError(f"Expected a plain filename: {name}")
    frames, pcm = read_pcm(ROOT / row["audio"])
    source_duration = frames / SAMPLE_RATE
    if abs(source_duration - float(row["duration_seconds"])) > .001:
        raise ValueError(f"Metadata duration disagrees with WAV: {name}")
    source_hash = hashlib.sha256(pcm).hexdigest()
    results = {}
    for seconds in durations:
        count = seconds * SAMPLE_RATE
        if frames < count:
            results[seconds] = dict(row, source_num_frames=frames, reason="shorter_than_requested_duration", requested_seconds=seconds)
            continue
        start, key = crop_start(frames, count, name, seed)
        destination = output / f"{seconds}s" / "audio" / name
        crop_hash = write_verified_crop(destination, pcm, start, count)
        path = destination.relative_to(ROOT).as_posix()
        results[seconds] = dict(
            file_name=name, label=row["label"], subject=row["subject"], audio=path,
            duration_seconds=seconds, condition="cropped", base_fold=int(row["base_fold"]),
            pair_id=row["pair_id"], matched_subset=row["matched_subset"] == "True",
            source_pair_id=row["pair_id"], source_matched_subset=row["matched_subset"] == "True",
            diagnosis_verified=row["diagnosis_verified"] == "True", old_split=row["old_split"],
            source_audio=row["audio"], source_num_frames=frames, source_duration_seconds=source_duration,
            crop_audio=path, crop_start_sample=start, crop_end_sample=start + count,
            crop_start_seconds=start / SAMPLE_RATE, crop_end_seconds=(start + count) / SAMPLE_RATE,
            crop_num_frames=count, crop_duration_seconds=seconds, crop_seed=seed,
            crop_random_key_sha256=key, source_pcm_sha256=source_hash, crop_pcm_sha256=crop_hash,
            noise_floor_proxy_dbfs=noise_proxy(pcm[start * 2:(start + count) * 2]),
            source_noise_floor_proxy_dbfs=float(row["noise_floor_proxy_dbfs"]),
        )
    return results


def eligible_pairs(rows, pairs):
    subjects = {r["subject"] for r in rows}
    kept, eligibility = [], []
    for pair in pairs:
        control = pair["control_subject"] in subjects
        aphasia = pair["aphasia_subject"] in subjects
        eligibility.append(dict(pair, control_has_eligible_audio=control,
                                aphasia_has_eligible_audio=aphasia, retained_complete_pair=control and aphasia))
        if control and aphasia:
            kept.append(pair)
    pair_ids = {p["pair_id"] for p in kept}
    for row in rows:
        row["matched_subset"] = row["source_pair_id"] in pair_ids
        row["pair_id"] = row["source_pair_id"] if row["matched_subset"] else ""
    return kept, eligibility


def derived_participants(rows, source_participants):
    grouped = collections.defaultdict(list)
    for row in rows:
        grouped[row["subject"]].append(row)
    participants = []
    for p in source_participants:
        items = grouped.get(p["subject"])
        if not items:
            continue
        participant = dict(p)
        participant.update(
            label=int(p["label"]), base_fold=int(p["base_fold"]),
            age_years=float(p["age_years"]) if p["age_years"] else None,
            healthy_control=p["healthy_control"] == "True", diagnosis_verified=p["diagnosis_verified"] == "True",
            source_n_recordings=int(p["n_recordings"]), n_recordings=len(items),
            source_matched_subset=p["matched_subset"] == "True", source_pair_id=p["pair_id"],
            matched_subset=items[0]["matched_subset"], pair_id=items[0]["pair_id"],
            mean_duration_seconds=float(np.mean([r["duration_seconds"] for r in items])),
            total_duration_seconds=sum(r["duration_seconds"] for r in items),
            mean_noise_floor_proxy_dbfs=float(np.mean([r["noise_floor_proxy_dbfs"] for r in items])),
        )
        participants.append(participant)
    return participants


def validate_version(directory, seconds, source_rows, source_pairs):
    """Read delivered CSVs and all WAVs independently, checking exact eligibility and CV coverage."""
    rows = read_csv(directory / "recordings.csv")
    expected = {r["file_name"]: r for r in source_rows if float(r["duration_seconds"]) >= seconds}
    excluded = read_csv(directory / "excluded_recordings.csv")
    if {r["file_name"] for r in rows} != set(expected) or len(rows) != len(expected):
        raise ValueError("Eligibility or unique-recording coverage failed")
    if {r["file_name"] for r in excluded} != {r["file_name"] for r in source_rows} - set(expected):
        raise ValueError("Exclusion coverage failed")
    eligible_subjects = {r["subject"] for r in rows}
    complete_pairs = [p for p in source_pairs if p["control_subject"] in eligible_subjects and p["aphasia_subject"] in eligible_subjects]
    matched_subjects = {p[k] for p in complete_pairs for k in ("control_subject", "aphasia_subject")}
    matched_names = {r["file_name"] for r in rows if r["subject"] in matched_subjects}
    for row in rows:
        original = expected[row["file_name"]]
        for key in ("label", "subject", "base_fold", "diagnosis_verified"):
            if row[key] != original[key]:
                raise ValueError(f"Changed frozen assignment or label: {key}, {row['file_name']}")
        frames, pcm = read_pcm(ROOT / row["audio"])
        if frames != seconds * SAMPLE_RATE or hashlib.sha256(pcm).hexdigest() != row["crop_pcm_sha256"]:
            raise ValueError(f"Audio length/hash check failed: {row['file_name']}")
        if (int(row["crop_end_sample"]) - int(row["crop_start_sample"]) != frames
                or int(row["crop_end_sample"]) > int(row["source_num_frames"])):
            raise ValueError("Invalid crop boundaries")
        if (row["matched_subset"] == "True") != (row["subject"] in matched_subjects):
            raise ValueError("Incomplete matched pair retained")
    test_counts = collections.Counter()
    checked = 0
    for run, rotation in enumerate(ROTATIONS, 1):
        for subset in ("full", "matched", "original_full", "original_matched"):
            names = []
            roles = collections.defaultdict(set)
            for role in ("train", "val", "test"):
                selected = read_csv(directory / f"fold_{run}" / subset / f"{role}.csv")
                checked += 1
                for r in selected:
                    if r["split"] != role or rotation[int(r["base_fold"]) - 1] != role:
                        raise ValueError("Changed fold rotation")
                    if not (ROOT / r["audio"]).is_file():
                        raise ValueError("Missing listed audio")
                    if r["label"] != expected[r["file_name"]]["label"]:
                        raise ValueError("Changed label")
                    if subset.startswith("original_") and r["audio"] != expected[r["file_name"]]["audio"]:
                        raise ValueError("Baseline does not point to original audio")
                    names.append(r["file_name"])
                    roles[r["subject"]].add(role)
                    if role == "test":
                        test_counts[subset, r["file_name"]] += 1
                if subset.startswith("original_"):
                    counterpart = read_csv(directory / f"fold_{run}" / subset.removeprefix("original_") / f"{role}.csv")
                    if {r["file_name"] for r in selected} != {r["file_name"] for r in counterpart}:
                        raise ValueError("Cropped/baseline comparison populations differ")
            if len(names) != len(set(names)) or set(names) != (matched_names if subset.endswith("matched") else set(expected)):
                raise ValueError("CV list coverage failed")
            if any(len(v) != 1 for v in roles.values()):
                raise ValueError("Participant leakage")
            for pair in complete_pairs:
                if roles[pair["control_subject"]] != roles[pair["aphasia_subject"]]:
                    raise ValueError("Pair leakage")
    for subset in ("full", "matched", "original_full", "original_matched"):
        for name in matched_names if subset.endswith("matched") else expected:
            if test_counts[subset, name] != 1:
                raise ValueError("Recording does not appear in test exactly once")
    report = dict(status="passed", checked_cv_lists=checked, exact_duration_seconds=seconds,
                  verified_wav_files=len(rows), recordings=len(rows), participants=len(eligible_subjects),
                  excluded_recordings=len(excluded), matched_pairs=len(complete_pairs), matched_recordings=len(matched_names),
                  source_pcm_slices_verified_during_creation=True, final_crop_hashes_verified=True,
                  original_labels_and_folds_preserved=True, participant_and_pair_isolation=True,
                  identical_cropped_and_original_comparison_ids=True)
    (directory / "validation.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def export_version(directory, seconds, results, source_rows, source_participants, source_pairs):
    rows = [item[seconds] for item in results if "reason" not in item[seconds]]
    excluded = [item[seconds] for item in results if "reason" in item[seconds]]
    pairs, eligibility = eligible_pairs(rows, source_pairs)
    originals = [dict(r, audio=r["source_audio"], duration_seconds=r["source_duration_seconds"],
                      condition="original", noise_floor_proxy_dbfs=r["source_noise_floor_proxy_dbfs"]) for r in rows]
    participants = derived_participants(rows, source_participants)
    original_participants = derived_participants(originals, source_participants)
    write_csv(directory / "recordings.csv", rows)
    write_csv(directory / "original_recordings.csv", originals)
    write_csv(directory / "excluded_recordings.csv", excluded,
              list(source_rows[0]) + ["source_num_frames", "reason", "requested_seconds"])
    write_csv(directory / "participants.csv", participants)
    write_csv(directory / "matched_pairs.csv", pairs, list(source_pairs[0]))
    write_csv(directory / "pair_eligibility.csv", eligibility)
    statistics = []
    for condition, recordings, ps_all in (("cropped", rows, participants), ("original", originals, original_participants)):
        for subset in ("full", "matched"):
            ps = [p for p in ps_all if subset == "full" or p["matched_subset"]]
            ids = {p["subject"] for p in ps}
            subset_rows = [r for r in recordings if r["subject"] in ids]
            groups = [("overall", "all", "all", ps)]
            groups.extend(("base_fold", f, "all", [p for p in ps if p["base_fold"] == f]) for f in range(1, 6))
            for run, rotation in enumerate(ROTATIONS, 1):
                folder = directory / f"fold_{run}" / (subset if condition == "cropped" else f"original_{subset}")
                folder.mkdir(parents=True, exist_ok=True)
                for role in ("train", "val", "test"):
                    selected = [dict(r, split=role) for r in subset_rows if rotation[r["base_fold"] - 1] == role]
                    write_csv(folder / f"{role}.csv", selected, list(recordings[0]) + ["split"])
                    groups.append(("cv_rotation", run, role, [p for p in ps if rotation[p["base_fold"] - 1] == role]))
            for scope, fold, role, selected_ps in groups:
                statistics.extend(dict(r, condition=condition, requested_duration_seconds=seconds)
                                  for r in stats(selected_ps, recordings, scope, subset, fold, role))
    write_csv(directory / "balance_statistics.csv", statistics)
    report = validate_version(directory, seconds, source_rows, source_pairs)
    print(f"{seconds}s: {report['recordings']} recordings, {report['participants']} participants; "
          f"{report['matched_pairs']} complete pairs / {report['matched_recordings']} matched recordings; validation passed", flush=True)
    return statistics, report


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--durations", nargs="+", type=int, default=[15, 20, 30])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    durations = sorted(set(args.durations))
    if not durations or min(durations) <= 0 or args.workers < 1:
        raise ValueError("Durations and workers must be positive")
    source_rows = read_csv(SOURCE / "recordings.csv")
    source_participants = read_csv(SOURCE / "participants.csv")
    source_pairs = read_csv(SOURCE / "matched_pairs.csv")
    inputs = [SOURCE / name for name in ("recordings.csv", "participants.csv", "matched_pairs.csv", "manifest.json")]
    input_hashes = {p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs}
    for seconds in durations:
        (OUTPUT / f"{seconds}s/audio").mkdir(parents=True, exist_ok=True)
    print(f"Preparing {durations}s variants from {len(source_rows)} recordings; seed={args.seed}", flush=True)
    results = []
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        jobs = executor.map(lambda r: process_recording(r, durations, args.seed, OUTPUT), source_rows)
        for i, result in enumerate(jobs, 1):
            results.append(result)
            if i % 100 == 0 or i == len(source_rows):
                print(f"Audio verified: {i}/{len(source_rows)} source recordings", flush=True)
    for result in results:
        eligible = [result[s] for s in durations if "reason" not in result[s]]
        for shorter, longer in zip(eligible, eligible[1:]):
            if not (longer["crop_start_sample"] <= shorter["crop_start_sample"] < shorter["crop_end_sample"] <= longer["crop_end_sample"]):
                raise ValueError("Nested crop consistency failed")
    retention, validation = [], []
    for seconds in durations:
        statistics, report = export_version(OUTPUT / f"{seconds}s", seconds, results, source_rows, source_participants, source_pairs)
        retention.extend(r for r in statistics if r["scope"] == "overall" and r["condition"] == "cropped")
        validation.append(report)
    if any(hashlib.sha256(p.read_bytes()).hexdigest() != input_hashes[p.relative_to(ROOT).as_posix()] for p in inputs):
        raise ValueError("Frozen source manifests changed during preparation")
    write_csv(OUTPUT / "retention_statistics.csv", retention)
    manifest = dict(durations_seconds=durations, seed=args.seed, sample_rate=SAMPLE_RATE, channels=1, sample_width_bytes=2,
                    input_sha256=input_hashes, versions=validation, nested_crops_verified=True,
                    crop_position_algorithm="SHA256(duration_bias_v1 NUL seed NUL filename) as a shared uniform 256-bit fraction; start=floor(fraction*(source_frames-crop_frames+1))",
                    crop_end_sample_convention="exclusive", numpy_version=np.__version__, padding=False,
                    speech_or_pause_removal=False, source_audio_modified=False, original_folds_modified=False)
    (OUTPUT / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    notes = [
        "Duration-bias experiment: fixed-length versions on frozen participant folds", "",
        f"Durations: {durations} seconds. Crop seed: {args.seed}. Format: mono 16 kHz PCM16 WAV.",
        "Each <duration>s/audio folder holds one exact-length continuous crop per eligible recording.",
        "Shorter recordings are excluded; no padding, silence removal, speech filtering, normalization or augmentation is applied.",
        "The same recording uses a shared SHA256-derived random fraction across durations; crop starts are uniform over valid sample offsets.",
        "Consequently, 15s crops are contained in 20s crops, which are contained in 30s crops whenever all are eligible.",
        "Crops are generated once and reused across all CV rotations, models, feature sets and training seeds.",
        "All audio paths in CSVs are relative to the project root. file_name retains the original basename; use audio to load the correct duration.",
        "recordings.csv is the cropped manifest; original_recordings.csv references the SAME eligible recordings at ORIGINAL full duration.",
        "crop_* fields always describe the associated crop, even in original-baseline lists. crop_end_sample is exclusive.",
        "Source and crop PCM SHA256 values, exact sample offsets, random key and seed are saved for every recording.",
        "excluded_recordings.csv lists only recordings shorter than the requested duration.",
        "No folds or labels are recomputed: base_fold, participant and original diagnosis flags are preserved.",
        "All eligible recordings stay in full lists, including surviving members of incomplete matched pairs.",
        "The matched subset includes only original pairs where BOTH participants retain at least one eligible recording; no rematching.",
        "source_pair_id/source_matched_subset preserve original matching. pair_id/matched_subset reflect complete-pair eligibility for this duration.",
        "pair_eligibility.csv contains every original pair and retention flags; matched_pairs.csv contains complete retained pairs only.",
        "fold_1 through fold_5 follow the original rotations. Each has train.csv, val.csv, test.csv under:",
        "  full/               cropped audio, all eligible recordings",
        "  matched/            cropped audio, complete matched pairs only",
        "  original_full/      original audio, identical IDs to full/",
        "  original_matched/   original audio, identical IDs to matched/",
        "Original comparison lists create no extra audio copies and support evaluating original models on the identical test population.",
        "They also support retraining an original-audio baseline on the same eligible training cohort if desired.",
        "balance_statistics.csv reports counts and demographics/audio summaries by class, base fold and CV role, for cropped and original conditions.",
        "The 20ms RMS 10th-percentile noise-floor proxy is recomputed from each crop; source_noise_floor_proxy_dbfs retains the original value.",
        "validation.json verifies exact lengths and PCM hashes, fold isolation, complete-pair membership, coverage, and identical baseline comparison IDs.",
        "All unresolved diagnostic labels remain as in the frozen input and are flagged. No clinical labels are inferred from duration.",
        "No ML features or model predictions are generated here. Re-extract every feature group from each selected cropped version before training.",
        "Fit learned preprocessing using training data only. Select hyperparameters using validation data and keep test data for final evaluation.",
        "Regenerate: .venv/Scripts/python.exe scripts/prepare_duration_bias.py --durations 15 20 30 --seed 42 --workers 4",
        "Reruns reuse a WAV only after verifying exact PCM equality; conflicting existing audio is never silently overwritten.",
    ]
    (OUTPUT / "README.txt").write_text("\n".join(notes) + "\n", encoding="utf-8")
    print(f"Completed: {OUTPUT}", flush=True)


if __name__ == "__main__":
    main()
