import argparse
import json
import os
import sys
from collections import defaultdict
from pathlib import Path
from mix.paths import ROOT, omomo_raw_folder

import joblib
import numpy as np
import torch
import trimesh
from scipy.spatial import cKDTree
from tqdm import tqdm


def parse_args():
    raw_root = omomo_raw_folder()
    processed_root = ROOT / 'data/smplx'
    repo_root = ROOT
    parser = argparse.ArgumentParser(description="Analyze valid ratios for the corrected SMPL-X OMOMO conversion.")
    parser.add_argument("--repo-root", type=Path, default=repo_root)
    parser.add_argument("--source-dir", type=Path, default=raw_root)
    parser.add_argument("--dataset-dir", type=Path, default=processed_root / "omomo_smplx_corrected_120")
    parser.add_argument("--thresholds-cm", type=float, nargs="+", default=[3, 5, 10, 15, 20])
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output-dir", type=Path, default=processed_root / "valid_analysis")
    return parser.parse_args()


def reconstruct_palms(model, source, device):
    length = len(source["trans"])
    pose = np.concatenate([
        np.asarray(source["root_orient"], dtype=np.float32),
        np.asarray(source["pose_body"], dtype=np.float32).reshape(length, 63),
        np.zeros((length, 6), dtype=np.float32),
    ], axis=1)
    betas = np.repeat(np.asarray(source["betas"], dtype=np.float32).reshape(-1, 16)[:1, :10], length, axis=0)
    translation = np.asarray(source["trans"], dtype=np.float32).reshape(length, 3)
    with torch.no_grad():
        joints = model(
            torch.from_numpy(betas).to(device),
            torch.from_numpy(pose).to(device),
            torch.from_numpy(translation).to(device),
            joints_only=True,
        )
    return joints[:, [28, 43]].cpu().numpy().astype(np.float32)


def get_tree(source_dir, source, tree_cache):
    obj_name = str(source["seq_name"]).split("_")[1]
    mean_scale = round(float(np.asarray(source["obj_scale"]).mean()), 4)
    key = (obj_name, mean_scale)
    if key not in tree_cache:
        mesh_path = source_dir / "captured_objects" / f"{obj_name}_cleaned_simplified.obj"
        mesh = trimesh.load(mesh_path, force="mesh", process=False)
        vertices = np.asarray(mesh.vertices, dtype=np.float32) * mean_scale
        tree_cache[key] = cKDTree(vertices)
    return obj_name, tree_cache[key]


def compute_distances(palms, source, tree):
    rotation = np.asarray(source["obj_rot"], dtype=np.float32).reshape(len(palms), 3, 3)
    translation = np.asarray(source["obj_trans"], dtype=np.float32).reshape(len(palms), 3)
    local_palms = np.einsum("tji,thj->thi", rotation, palms - translation[:, None, :])
    distances, _ = tree.query(local_palms.reshape(-1, 3), k=1)
    return distances.reshape(len(palms), 2).astype(np.float32)


def safe_percent(numerator, denominator):
    return float(numerator / denominator * 100) if denominator else 0.0


def analyze_split(split, source_dir, dataset_dir, thresholds_cm, model, device):
    source_data = joblib.load(source_dir / f"{split}_diffusion_manip_seq_joints24.p")
    converted = joblib.load(dataset_dir / "annot" / f"{split}.pkl")
    windows_by_source = defaultdict(list)
    for window in converted:
        meta = window["meta"]
        windows_by_source[int(meta["source_index"])].append((int(meta["source_start"]), int(meta["source_end"]), str(meta["seq_name"]).split("_")[1]))

    thresholds = np.asarray(thresholds_cm, dtype=np.float64) / 100
    left_parts = []
    right_parts = []
    window_counts = {str(cm): {"any": 0, "left": 0, "right": 0, "both": 0} for cm in thresholds_cm}
    object_counts = defaultdict(lambda: {str(cm): [0, 0] for cm in thresholds_cm})
    object_totals = defaultdict(int)
    tree_cache = {}

    for source_index, windows in tqdm(windows_by_source.items(), desc=f"Valid {split}"):
        source = source_data[source_index] if isinstance(source_data, dict) else source_data[source_index]
        palms = reconstruct_palms(model, source, device)
        obj_name, tree = get_tree(source_dir, source, tree_cache)
        distances = compute_distances(palms, source, tree)
        for start, end, _ in windows:
            window_distances = distances[start:end]
            left_parts.append(window_distances[:, 0])
            right_parts.append(window_distances[:, 1])
            object_totals[obj_name] += int(window_distances.shape[0] * 2)
            for cm, threshold in zip(thresholds_cm, thresholds):
                mask = window_distances <= threshold
                key = str(cm)
                window_counts[key]["left"] += int(mask[:, 0].any())
                window_counts[key]["right"] += int(mask[:, 1].any())
                window_counts[key]["any"] += int(mask.any())
                window_counts[key]["both"] += int(mask[:, 0].any() and mask[:, 1].any())
                object_counts[obj_name][key][0] += int(mask.sum())
                object_counts[obj_name][key][1] += int(mask.size)

    left = np.concatenate(left_parts)
    right = np.concatenate(right_parts)
    both = np.concatenate([left, right])
    result = {
        "split": split,
        "source_sequences_used": len(windows_by_source),
        "windows": len(converted),
        "real_frames": int(left.size),
        "hand_frames": int(both.size),
        "distance_percentiles_cm": {
            "left": {str(p): float(np.percentile(left, p) * 100) for p in [1, 5, 10, 25, 50, 75, 90, 95]},
            "right": {str(p): float(np.percentile(right, p) * 100) for p in [1, 5, 10, 25, 50, 75, 90, 95]},
            "both": {str(p): float(np.percentile(both, p) * 100) for p in [1, 5, 10, 25, 50, 75, 90, 95]},
        },
        "thresholds": {},
        "objects": {},
    }
    for cm, threshold in zip(thresholds_cm, thresholds):
        key = str(cm)
        positive_rate = float((both <= threshold).mean())
        result["thresholds"][key] = {
            "threshold_cm": float(cm),
            "valid_percent_all": positive_rate * 100,
            "valid_percent_left": float((left <= threshold).mean() * 100),
            "valid_percent_right": float((right <= threshold).mean() * 100),
            "negative_to_positive_ratio": float((1 - positive_rate) / max(positive_rate, 1e-12)),
            "window_any_contact_percent": safe_percent(window_counts[key]["any"], len(converted)),
            "window_left_contact_percent": safe_percent(window_counts[key]["left"], len(converted)),
            "window_right_contact_percent": safe_percent(window_counts[key]["right"], len(converted)),
            "window_both_hands_contact_percent": safe_percent(window_counts[key]["both"], len(converted)),
        }
    for obj_name in sorted(object_totals):
        result["objects"][obj_name] = {
            str(cm): safe_percent(object_counts[obj_name][str(cm)][0], object_counts[obj_name][str(cm)][1]) for cm in thresholds_cm
        }
    return result


def markdown_report(results, thresholds_cm):
    lines = [
        "# 修正后 SMPL-X 数据集 Valid 统计报告",
        "",
        "本报告基于 `data_slim` 原始 SMPL-X 动作、掌心关节28/43与物体表面的最近距离。统计使用修正后的120帧窗口分布，重叠窗口会按照实际训练样本重复计权，短窗口只统计真实帧。",
        "",
    ]
    for result in results:
        lines.extend([
            f"## {result['split'].upper()}",
            "",
            f"- 使用原始序列：{result['source_sequences_used']}",
            f"- 转换窗口：{result['windows']}",
            f"- 真实帧：{result['real_frames']}",
            f"- Hand-frame：{result['hand_frames']}",
            "",
            "### 帧级 Valid 比例",
            "",
            "| 阈值 | 全部 | 左掌 | 右掌 | 负/正比例 |",
            "|---:|---:|---:|---:|---:|",
        ])
        for cm in thresholds_cm:
            stats = result["thresholds"][str(cm)]
            lines.append(f"| {cm:g}cm | {stats['valid_percent_all']:.2f}% | {stats['valid_percent_left']:.2f}% | {stats['valid_percent_right']:.2f}% | {stats['negative_to_positive_ratio']:.2f} |")
        lines.extend([
            "",
            "### 窗口级覆盖",
            "",
            "| 阈值 | 任意接触 | 左掌接触 | 右掌接触 | 双手都接触 |",
            "|---:|---:|---:|---:|---:|",
        ])
        for cm in thresholds_cm:
            stats = result["thresholds"][str(cm)]
            lines.append(f"| {cm:g}cm | {stats['window_any_contact_percent']:.2f}% | {stats['window_left_contact_percent']:.2f}% | {stats['window_right_contact_percent']:.2f}% | {stats['window_both_hands_contact_percent']:.2f}% |")
        percentiles = result["distance_percentiles_cm"]
        lines.extend([
            "",
            "### 距离分位数（cm）",
            "",
            "| 手 | P1 | P5 | P10 | P25 | P50 | P75 | P90 | P95 |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for hand in ["left", "right", "both"]:
            values = percentiles[hand]
            lines.append(f"| {hand} | " + " | ".join(f"{values[str(p)]:.2f}" for p in [1, 5, 10, 25, 50, 75, 90, 95]) + " |")
        lines.append("")
    lines.extend([
        "## 统计口径",
        "",
        "- `valid@Xcm = 1`：SMPL-X中指根掌心关节到当前帧物体网格表面的最近距离不超过X厘米。",
        "- 使用原始 `data_slim` 的 SMPL-X `trans`、root orientation、body pose、object rotation/translation；刚体坐标转换不改变距离。",
        "- 这里只统计几何 valid，尚未生成正式 contact cache，也没有将结果写入原始数据目录。",
        "- `negative_to_positive_ratio` 可作为 BCE `pos_weight` 的数据基准，但最终权重仍需结合 precision/recall 调整。",
        "",
    ])
    return "\n".join(lines)


def main():
    args = parse_args()
    repo_root = args.repo_root.resolve()
    source_dir = args.source_dir.resolve()
    dataset_dir = args.dataset_dir.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    os.chdir(repo_root)
    sys.path.insert(0, str(repo_root))
    from utils.smpl_torch_batch import SMPLXModel

    device = torch.device(args.device)
    model = SMPLXModel(device=device, model_path=str(repo_root / "data/SMPLX_NEUTRAL.pkl"), data_type=torch.float32)
    model.eval()
    results = [analyze_split(split, source_dir, dataset_dir, args.thresholds_cm, model, device) for split in ["train", "test"]]
    payload = {"reference": "SMPL-X native joints 28/43", "thresholds_cm": args.thresholds_cm, "results": results}
    (output_dir / "valid_report.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    (output_dir / "SMPL-X修正数据集Valid统计报告.md").write_text(markdown_report(results, args.thresholds_cm), encoding="utf-8")
    print(json.dumps(payload, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
