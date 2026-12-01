"""为修正后的 SMPL-X 数据生成 5cm contact cache 和 affordance。
基于 omomo_smplx_corrected_120/ 目录，使用 SMPL-X 掌心关节 28/43。
"""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from mix.paths import DATA_FOLDER, ROOT

import joblib
import numpy as np
import torch
import trimesh
from scipy.spatial import cKDTree
from tqdm import tqdm


def parse_args():
    script_dir = DATA_FOLDER / 'smplx'
    parser = argparse.ArgumentParser(description="Generate 5cm SMPL-X contact cache for corrected data.")
    parser.add_argument("--repo-root", type=Path, help="Use the body model under DIR/data")
    parser.add_argument("--data-root", type=Path, default=script_dir / "omomo_smplx_corrected_120")
    parser.add_argument("--splits", nargs="+", default=["train", "test"])
    parser.add_argument("--threshold-cm", type=float, default=5.0)
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output-root", type=Path, default=script_dir / "cache_corrected_5cm")
    return parser.parse_args()


def load_sequences(data_root, split):
    annot_file = data_root / "annot" / f"{split}.pkl"
    sequences = joblib.load(annot_file)
    return sequences


def extract_sequence(sequence):
    frames = sequence["frames"]
    people = [frame["person1"] for frame in frames]
    poses = np.stack([np.asarray(person["pose"], dtype=np.float32) for person in people])
    betas = np.stack([np.asarray(person["betas"], dtype=np.float32) for person in people])
    pelvis = np.stack([np.asarray(person["trans"], dtype=np.float32) for person in people])
    trajectory = np.stack([np.asarray(frame["obj_pose"], dtype=np.float32).reshape(4, 4) for frame in frames])
    return poses, betas, pelvis, trajectory


def get_mesh_data(data_root, obj_rel, mesh_cache):
    obj_path = data_root / obj_rel
    key = str(obj_path)
    if key not in mesh_cache:
        mesh = trimesh.load(obj_path, force="mesh", process=False)
        vertices = np.asarray(mesh.vertices, dtype=np.float32)
        normals = np.asarray(mesh.vertex_normals, dtype=np.float32)
        mesh_cache[key] = {"mesh": mesh, "vertices": vertices, "normals": normals, "tree": cKDTree(vertices)}
    return obj_path, mesh_cache[key]


def reconstruct_palms(model, poses, betas, translation, device):
    pose_tensor = torch.from_numpy(poses).to(device)
    beta_tensor = torch.from_numpy(betas).to(device)
    translation_tensor = torch.from_numpy(translation).to(device)
    with torch.no_grad():
        joints = model(beta_tensor, pose_tensor, translation_tensor, joints_only=True)
        palms = joints[:, [28, 43]]
    reconstruction_error = torch.zeros((len(poses),), device=device, dtype=palms.dtype)
    return palms.cpu().numpy().astype(np.float32), reconstruction_error.cpu().numpy().astype(np.float32)


def nearest_surface(palms, trajectory, mesh_data):
    rotation = trajectory[:, :3, :3]
    translation = trajectory[:, :3, 3]
    local_palms = np.einsum("tji,thj->thi", rotation, palms - translation[:, None, :])
    distances, indices = mesh_data["tree"].query(local_palms.reshape(-1, 3), k=1)
    distances = distances.reshape(local_palms.shape[:2]).astype(np.float32)
    indices = indices.reshape(local_palms.shape[:2]).astype(np.int32)
    local_points = mesh_data["vertices"][indices]
    local_normals = mesh_data["normals"][indices]
    points = np.einsum("tij,thj->thi", rotation, local_points) + translation[:, None, :]
    normals = np.einsum("tij,thj->thi", rotation, local_normals)
    normal_norm = np.linalg.norm(normals, axis=-1, keepdims=True)
    normals = np.divide(normals, normal_norm, out=np.zeros_like(normals), where=normal_norm > 1e-8)
    return distances, indices, points.astype(np.float32), normals.astype(np.float32)


def cache_name(sequence_index, sequence):
    stem = Path(sequence["meta"]["obj_path"]).stem
    return f"{stem}_seq{sequence_index:05d}.npz"


def generate_split(repo_root, data_root, split, threshold, output_root, model, device):
    sequences = load_sequences(data_root, split)
    contact_dir = output_root / split / f"contacts_{int(threshold*100)}cm"
    affordance_dir = output_root / split / "affordance"
    contact_dir.mkdir(parents=True, exist_ok=True)
    affordance_dir.mkdir(parents=True, exist_ok=True)
    mesh_cache = {}
    vertex_scores = {}
    object_paths = {}
    valid_count = 0
    total_count = 0
    pelvis_errors = []

    for sequence_index, sequence in enumerate(tqdm(sequences, desc=f"SMPL-X {split} {threshold*100:.0f}cm")):
        poses, betas, pelvis, trajectory = extract_sequence(sequence)
        palms, pelvis_error = reconstruct_palms(model, poses, betas, pelvis, device)
        obj_rel = sequence["meta"]["obj_path"]
        obj_path, mesh_data = get_mesh_data(data_root, obj_rel, mesh_cache)
        distances, indices, points, normals = nearest_surface(palms, trajectory, mesh_data)
        valid = distances <= threshold
        np.savez_compressed(
            contact_dir / cache_name(sequence_index, sequence),
            points=points[:, None],
            normals=normals[:, None],
            valid=valid[:, None].astype(np.float32),
            indices=indices[:, None],
            distances=distances[:, None],
            palm_positions=palms[:, None],
            pelvis_alignment_error_m=pelvis_error,
        )
        obj_key = str(obj_path)
        if obj_key not in vertex_scores:
            vertex_scores[obj_key] = np.zeros(mesh_data["vertices"].shape[0], dtype=np.float64)
            object_paths[obj_key] = obj_path
        np.add.at(vertex_scores[obj_key], indices[valid], 1.0)
        valid_count += int(valid.sum())
        total_count += int(valid.size)
        pelvis_errors.append(pelvis_error)

    for obj_key, scores in tqdm(vertex_scores.items(), desc=f"Affordance {split}"):
        obj_path = object_paths[obj_key]
        mesh_data = mesh_cache[obj_key]
        np.random.seed(42)
        sampled_points, _ = mesh_data["mesh"].sample(1024, return_index=True)
        _, nearest_indices = mesh_data["tree"].query(np.asarray(sampled_points, dtype=np.float32), k=1)
        if scores.max() > 0:
            scores = scores / scores.max()
        sampled_scores = scores[nearest_indices].astype(np.float32)
        path_hash = hashlib.md5(str(obj_path).encode("utf-8")).hexdigest()[:8]
        np.savez_compressed(affordance_dir / f"{obj_path.stem}_{path_hash}.npz", sampled_scores=sampled_scores)
        np.savez_compressed(affordance_dir / f"{obj_path.stem}.npz", sampled_scores=sampled_scores)

    pelvis_errors = np.concatenate(pelvis_errors)
    summary = {
        "split": split,
        "sequences": len(sequences),
        "hand_frames": total_count,
        "threshold_cm": threshold * 100,
        "valid_percent": valid_count / max(total_count, 1) * 100,
        "pelvis_alignment_error_max_cm": float(pelvis_errors.max() * 100),
        "dataset": str(data_root),
        "reference": "SMPL-X native palm joints 28/43",
        "translation_semantics": "annotation trans is passed directly to SMPL-X transl without pelvis realignment",
        "contact_dir": str(contact_dir),
        "affordance_dir": str(affordance_dir),
    }
    (output_root / split / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def main():
    args = parse_args()
    repo_root = args.repo_root.resolve() if args.repo_root else ROOT
    body_root = repo_root / "data" if args.repo_root else DATA_FOLDER
    data_root = args.data_root.resolve()
    output_root = args.output_root.resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    os.chdir(repo_root)
    sys.path.insert(0, str(repo_root))
    from utils.smpl_torch_batch import SMPLXModel

    if not args.device.startswith("cuda"):
        raise ValueError("SMPL-X contact cache 生成必须使用 CUDA，请使用 --device cuda 或 --device cuda:0")
    if not torch.cuda.is_available():
        raise RuntimeError("配置要求使用 GPU，但当前 CUDA 不可用；不会退回 CPU。")
    device = torch.device(args.device)
    torch.cuda.set_device(device)
    model = SMPLXModel(device=device, model_path=str(body_root / "SMPLX_NEUTRAL.pkl"))
    model.eval()
    
    print(f"数据路径: {data_root}")
    print(f"输出路径: {output_root}")
    print(f"阈值: {args.threshold_cm}cm")
    
    summaries = []
    for split in args.splits:
        summaries.append(generate_split(repo_root, data_root, split, args.threshold_cm / 100, output_root, model, device))
    
    (output_root / "summary.json").write_text(json.dumps(summaries, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n生成完成:")
    print(json.dumps(summaries, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
