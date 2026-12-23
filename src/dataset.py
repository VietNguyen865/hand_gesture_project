from collections import Counter
from pathlib import Path, PurePosixPath
import json
import random
import tarfile

import cv2
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from . import config


CLASSES = config.GESTURE_CLASSES
LABEL_MAP = {
    "like": "thumbs_up",
    "thumbs_up": "thumbs_up",
    "dislike": "thumbs_down",
    "thumbs_down": "thumbs_down",
    "stop": "stop_palm",
    "stop_palm": "stop_palm",
    "ok": "ok",
}
MANIFEST_COLUMNS = (
    "sample_id", "source_id", "shard", "source_label", "project_label",
    "official_split", "experiment_split", "crop_bbox_x1", "crop_bbox_y1",
    "crop_bbox_x2", "crop_bbox_y2", "bbox_padding_ratio", "selection_seed",
)


def find_project_root(start=None):
    start = Path.cwd() if start is None else Path(start)
    for candidate in (start.resolve(), *start.resolve().parents):
        if (candidate / "src" / "__init__.py").is_file() and (candidate / "experiments").is_dir():
            return candidate
    raise FileNotFoundError("Mở Jupyter từ thư mục project hoặc experiments.")


def _source_rows(data_root, split):
    source_manifest = data_root / "metadata" / "hagrid_v1_manifest.parquet"
    if not source_manifest.is_file():
        raise FileNotFoundError(f"Thiếu {source_manifest}. Tải dữ liệu theo README.")
    rows = pd.read_parquet(source_manifest)
    rows = rows.loc[rows["split"].eq(split)].copy()
    if split == "train":
        prompt_path = data_root / "HaGRID_V1_train_prompt.jsonl"
        if not prompt_path.is_file():
            raise FileNotFoundError(f"Thiếu {prompt_path}.")
        labels = {}
        with prompt_path.open(encoding="utf-8") as stream:
            for line in stream:
                if line.strip():
                    item = json.loads(line)
                    labels[Path(item["image"]).stem] = str(item["label"]).lower()
        rows["source_label"] = rows["source_id"].map(labels)
    else:
        rows["source_label"] = rows["gesture"].astype(str).str.lower()
    if rows["source_label"].isna().any():
        raise ValueError(f"Có nhãn nguồn bị thiếu trong split {split}.")
    rows["project_label"] = rows["source_label"].map(lambda label: LABEL_MAP.get(label, "other"))
    return rows


def _select_rows(rows, per_class, seed):
    rng = random.Random(seed)
    chosen = []
    for label in CLASSES:
        subset = rows.loc[rows["project_label"].eq(label)].sort_values("sample_id")
        if len(subset) < per_class:
            raise ValueError(f"Lớp {label} có {len(subset)} ảnh, cần {per_class}.")
        indices = list(subset.index)
        rng.shuffle(indices)
        chosen.extend(rows.loc[indices[:per_class]].to_dict("records"))
    rng.shuffle(chosen)
    return chosen


def _bbox_from_archive(archive, sample_id, padding=0.05):
    member = archive.extractfile(f"{sample_id}.vertices.json")
    if member is None:
        raise FileNotFoundError(f"Không có vertices.json cho {sample_id}.")
    box = json.loads(member.read().decode("utf-8"))["bbox"]
    x1, y1, x2, y2 = map(float, box)
    px, py = (x2 - x1) * padding, (y2 - y1) * padding
    return max(0, int(np.floor(x1 - px))), max(0, int(np.floor(y1 - py))), min(512, int(np.ceil(x2 + px))), min(512, int(np.ceil(y2 + py)))


def create_shared_manifest(root=None, seed=42):
    root = find_project_root() if root is None else Path(root)
    data_root = root / "data" / "manus_hagrid"
    train_rows = _select_rows(_source_rows(data_root, "train"), 500, seed)
    test_rows = _select_rows(_source_rows(data_root, "test"), 200, seed + 1)
    fit_rows, val_rows = train_test_split(
        train_rows, test_size=0.2, random_state=seed,
        stratify=[row["project_label"] for row in train_rows],
    )
    all_rows = [("train", row) for row in fit_rows] + [("validation", row) for row in val_rows] + [("test", row) for row in test_rows]
    by_shard = {}
    for split, row in all_rows:
        by_shard.setdefault(row["shard"], []).append((split, row))
    output = []
    for relative_shard, selected in by_shard.items():
        shard = data_root.joinpath(*PurePosixPath(relative_shard).parts)
        if not shard.is_file():
            raise FileNotFoundError(f"Thiếu shard: {shard}")
        with tarfile.open(shard, "r:*") as archive:
            for split, row in selected:
                x1, y1, x2, y2 = _bbox_from_archive(archive, row["sample_id"])
                output.append({
                    "sample_id": row["sample_id"], "source_id": row["source_id"],
                    "shard": relative_shard, "source_label": row["source_label"],
                    "project_label": row["project_label"], "official_split": row["split"],
                    "experiment_split": split, "crop_bbox_x1": x1, "crop_bbox_y1": y1,
                    "crop_bbox_x2": x2, "crop_bbox_y2": y2, "bbox_padding_ratio": 0.05,
                    "selection_seed": seed + int(row["split"] == "test"),
                })
    manifest = pd.DataFrame(output, columns=MANIFEST_COLUMNS).sort_values(
        ["experiment_split", "project_label", "sample_id"]
    ).reset_index(drop=True)
    destination = root / "data" / "metadata" / "person1_hagrid_v1_seed42_splits.csv"
    destination.parent.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(destination, index=False)
    return manifest


def load_shared_manifest(root=None):
    root = find_project_root() if root is None else Path(root)
    path = root / "data" / "metadata" / "person1_hagrid_v1_seed42_splits.csv"
    manifest = pd.read_csv(path) if path.is_file() else create_shared_manifest(root)
    if not set(MANIFEST_COLUMNS).issubset(manifest.columns):
        raise ValueError("Manifest dùng chung thiếu cột.")
    expected = {"train": 2000, "validation": 500, "test": 1000}
    if manifest["experiment_split"].value_counts().to_dict() != expected:
        raise ValueError("Split phải là 2000 train, 500 validation, 1000 test.")
    if manifest["sample_id"].duplicated().any():
        raise ValueError("sample_id bị trùng giữa các split.")
    for split, count in expected.items():
        counts = Counter(manifest.loc[manifest["experiment_split"].eq(split), "project_label"])
        if any(counts[label] != count // len(CLASSES) for label in CLASSES):
            raise ValueError(f"Split {split} không cân bằng 5 lớp.")
    return manifest


def load_bbox_crops(root=None, manifest=None):
    root = find_project_root() if root is None else Path(root)
    manifest = load_shared_manifest(root) if manifest is None else manifest
    data_root = root / "data" / "manus_hagrid"
    records = [None] * len(manifest)
    for shard_name, frame in manifest.groupby("shard", sort=False):
        shard = data_root.joinpath(*PurePosixPath(str(shard_name)).parts)
        if not shard.is_file():
            raise FileNotFoundError(f"Thiếu shard: {shard}. Tải dữ liệu theo README.")
        with tarfile.open(shard, "r:*") as archive:
            for index, row in frame.iterrows():
                member = archive.extractfile(f"{row.sample_id}.full_rgb.png")
                if member is None:
                    raise FileNotFoundError(f"Không có full_rgb cho {row.sample_id}.")
                image = cv2.imdecode(np.frombuffer(member.read(), np.uint8), cv2.IMREAD_COLOR)
                if image is None:
                    raise ValueError(f"Không đọc được ảnh {row.sample_id}.")
                x1, y1, x2, y2 = (int(row[f"crop_bbox_{key}"]) for key in ("x1", "y1", "x2", "y2"))
                crop = image[y1:y2, x1:x2].copy()
                if crop.size == 0:
                    raise ValueError(f"BBox rỗng: {row.sample_id}.")
                records[index] = {"image": crop, "label": row.project_label,
                                  "source_label": row.source_label, "sample_id": row.sample_id,
                                  "split": row.experiment_split}
    return {split: [records[i] for i in manifest.index[manifest["experiment_split"].eq(split)]]
            for split in ("train", "validation", "test")}
