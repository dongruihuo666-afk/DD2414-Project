"""Export recorded depth-study metrics and matched masks from the RPL archive."""

import argparse
import base64
import csv
import hashlib
from io import BytesIO
import json
import math
from pathlib import Path
import sys


ARMS = {"dino-only": "DINO-only", "dino-metric-depth-bev": "DINO + metric depth"}
COUNTS = ("tp", "fp", "fn", "tn")
SCORES = ("vehicle_iou", "precision", "recall", "f1")
STEPS_PER_EPOCH = 5626
LOSS_NAMES = dict(loss="total", image="image_dino", bev="fused_bev_dino",
                  metric_depth_bev="metric_depth")


def scores(counts):
    tp, fp, fn, _ = (counts[key] for key in COUNTS)
    return {key: num / den if den else None for key, (num, den) in zip(
        SCORES, ((tp, tp + fp + fn), (tp, tp + fp), (tp, tp + fn), (2 * tp, 2 * tp + fp + fn)))}


def training_means(logs, first_update, provenance, depth_enabled):
    fields = tuple(key for key in LOSS_NAMES if depth_enabled or key != "metric_depth_bev")
    sums = [{key: [] for key in fields} for _ in range(50)]
    expected = first_update
    for content, last_update in logs:
        for line in content.splitlines():
            row = json.loads(line)
            update = row["update"]
            if update > last_update:
                break
            if update != expected:
                raise ValueError(f"Expected committed update {expected}, got {update}")
            epoch = (update - 1) // STEPS_PER_EPOCH
            for key in fields:
                value = row[key]
                if not math.isfinite(value):
                    raise ValueError(f"Nonfinite {key} at update {update}")
                sums[epoch][key].append(value)
            expected += 1
    if expected != 50 * STEPS_PER_EPOCH + 1:
        raise ValueError(f"Log ended before update {50 * STEPS_PER_EPOCH}")
    means = []
    for epoch in sums:
        seen = len(epoch["loss"])
        mean = {LOSS_NAMES[key]: math.fsum(values) / seen for key, values in epoch.items()}
        if seen != STEPS_PER_EPOCH:
            provenance["partial_epoch_1_observed_means"] = mean
        means.append((seen, mean if seen == STEPS_PER_EPOCH else {}))
    return means


def collect(root, original_root):
    manifest = json.loads((root / "backup_manifest.json").read_text())
    if manifest["status"] != "verified":
        raise ValueError("A verified RPL backup is required")
    hashes = {}

    def read(path):
        content = (root / path).read_bytes()
        digest = hashlib.sha256(content).hexdigest()
        if digest != manifest["sha256"][path]:
            raise ValueError(f"Archive hash mismatch for {path}")
        hashes[path] = digest
        return content

    def load(path):
        return json.loads(read(path))

    result = dict(pretraining=[], finetuning=[], scenes=[], panels=[], provenance={
        "archive": str(root), "archive_file_sha256": hashes, "runs": {}})
    token_sets = []
    matching_sample_sets = []
    for arm in ARMS:
        pretrain = f"{arm}/pretrain"
        finetune = f"{arm}/end_to_end_segmentation"
        run = {}
        result["provenance"]["runs"][arm] = run
        summaries = {}
        for stage, path, epochs in (("pretraining", pretrain, 50), ("finetuning", finetune, 5)):
            summary = load(f"{path}/summary.json")
            config = load(f"{path}/config.json")
            if (summary["status"] != "complete" or config != summary["config"]
                    or config["treatment"] != arm or config["epochs"] != epochs
                    or config["source_code_commit"] != "a31f9039f9fe3e265a503a1ffdedc03b71e361a0"
                    or set(summary["progress"]["validations"]) != {str(i) for i in range(1, epochs + 1)}):
                raise ValueError(f"Unexpected archived run protocol for {path}")
            run[f"{stage}_config"] = config
            summaries[stage] = summary["progress"]["validations"]
        migration = load(f"{pretrain}/runtime_migration.json")
        cutoff = migration["update"]
        prefix = original_root / pretrain / "metrics.jsonl" if original_root else None
        available = prefix is not None and prefix.is_file()
        run["training_log_coverage"] = coverage = {
            "first_recovery_update": cutoff + 1,
            "original_prefix": str(prefix) if prefix is not None else str(
                Path(migration["source"]).parents[1] / "metrics.jsonl"),
            "prefix_status": "available" if available else "unavailable",
            "updates_missing_from_export": 0 if available else cutoff,
        }
        logs = []
        if available:
            content = prefix.read_bytes()
            coverage["original_log_sha256"] = hashlib.sha256(content).hexdigest()
            logs.append((content, cutoff))
        logs.append((read(f"{pretrain}/metrics.jsonl"), 50 * STEPS_PER_EPOCH))
        means = training_means(logs, 1 if available else cutoff + 1, coverage, arm != "dino-only")
        for epoch, (seen, mean) in enumerate(means, start=1):
            validation = load(f"{pretrain}/validation/epoch{epoch:03d}/summary.json")
            if validation != summaries["pretraining"][str(epoch)] or validation["samples"] != 6019:
                raise ValueError(f"Pretraining validation mismatch for {arm} epoch {epoch}")
            row = dict(treatment=arm, epoch=epoch, train_updates_present=seen,
                       train_updates_expected=STEPS_PER_EPOCH, validation_samples=6019)
            for source_key, label in LOSS_NAMES.items():
                row[f"train_{label}_mean"] = mean.get(label)
                row[f"validation_{label}"] = validation["losses"].get(source_key)
            result["pretraining"].append(row)
        for epoch in range(1, 6):
            directory = f"{finetune}/validation/epoch{epoch:03d}"
            validation = load(f"{directory}/summary.json")
            if validation != summaries["finetuning"][str(epoch)] or validation["samples"] != 6019:
                raise ValueError(f"Finetuning validation mismatch for {arm} epoch {epoch}")
            for key, value in scores(validation).items():
                if not math.isclose(value, validation[key], abs_tol=1e-10):
                    raise ValueError(f"Metric/count mismatch for {arm} epoch {epoch} {key}")
            result["finetuning"].append(dict(treatment=arm, epoch=epoch, samples=6019,
                                            **{key: validation[key] for key in (*SCORES, *COUNTS)}))
            if epoch < 4:
                continue
            scene_rows, tokens = {}, set()
            for line in read(f"{directory}/per_frame.jsonl").splitlines():
                frame = json.loads(line)
                if frame["token"] in tokens:
                    raise ValueError("Duplicated validation token")
                tokens.add(frame["token"])
                row = scene_rows.setdefault(frame["scene_token"], dict(samples=0, **dict.fromkeys(COUNTS, 0)))
                row["samples"] += 1
                for key in COUNTS:
                    row[key] += frame[key]
            if (len(tokens) != 6019 or len(scene_rows) != 150
                    or any(sum(row[key] for row in scene_rows.values()) != validation[key] for key in COUNTS)):
                raise ValueError(f"Scene coverage/count mismatch for {arm} epoch {epoch}")
            matching_sample_sets.append(tokens)
            for scene, row in sorted(scene_rows.items()):
                result["scenes"].append(dict(treatment=arm, epoch=epoch, scene_token=scene, **row, **scores(row)))
            token_sets.append((arm, epoch, directory, {
                path.rsplit("/mask_", 1)[1].removesuffix(".png")
                for path in manifest["sha256"] if path.startswith(f"{directory}/mask_")}))
    if any(tokens != matching_sample_sets[0] for tokens in matching_sample_sets):
        raise ValueError("Validation frame sets differ across arms or epochs")
    for token in sorted(set.intersection(*(tokens for _, _, _, tokens in token_sets)))[:2]:
        for arm, epoch, directory, _ in token_sets:
            path = f"{directory}/mask_{token}.png"
            result["panels"].append(dict(sample_token=token, treatment=arm, epoch=epoch,
                                         source=path, png=base64.b64encode(read(path)).decode("ascii")))
    return result


def write(bundle, output):
    from PIL import Image, ImageDraw

    output.mkdir(parents=True, exist_ok=False)
    for key in ("pretraining", "finetuning", "scenes"):
        rows = bundle[key]
        with (output / f"{key}.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    panels = bundle["panels"]
    provenance = bundle["provenance"]
    provenance["panels"] = [{key: value for key, value in row.items() if key != "png"} for row in panels]
    for token in sorted({row["sample_token"] for row in panels}):
        rows = sorted((row for row in panels if row["sample_token"] == token),
                      key=lambda row: (row["epoch"], list(ARMS).index(row["treatment"])))
        images = [Image.open(BytesIO(base64.b64decode(row["png"]))).convert("RGB") for row in rows]
        width, height = images[0].size
        sheet = Image.new("RGB", (width, len(images) * (height + 36)), "white")
        for index, (row, image) in enumerate(zip(rows, images)):
            y = index * (height + 36)
            label = f"{ARMS[row['treatment']]} | Finetuning epoch {row['epoch']} | Sample {token}"
            # Scale the default bitmap font so the labels stay legible at report size.
            header = Image.new("RGB", (width // 2, 18), "#e6edf5")
            ImageDraw.Draw(header).text((10, 4), label, fill="#182338")
            sheet.paste(header.resize((width, 36), Image.Resampling.NEAREST), (0, y))
            sheet.paste(image, (0, y + 36))
        sheet.save(output / f"masks_{token}.png", optimize=True)
    (output / "provenance.json").write_text(json.dumps(provenance, indent=2, sort_keys=True) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    archive = actions.add_parser("collect")
    archive.add_argument("--archive", type=Path, required=True)
    archive.add_argument("--original-root", type=Path)
    local = actions.add_parser("write")
    local.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.action == "collect":
        json.dump(collect(args.archive, args.original_root), sys.stdout, allow_nan=False)
    else:
        write(json.load(sys.stdin), args.output)


if __name__ == "__main__":
    main()
