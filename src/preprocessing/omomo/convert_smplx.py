import argparse
import json
import os
import shutil
import sys
from pathlib import Path
from mix.paths import DATA_FOLDER, ROOT, omomo_raw_folder

import joblib
import numpy as np
import torch
import trimesh
from scipy.spatial.transform import Rotation
from tqdm import tqdm


Z_UP_TO_Y_UP = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]], dtype=np.float32)


def parse_args():
    raw_root = omomo_raw_folder()
    processed_root = DATA_FOLDER / 'smplx'
    parser = argparse.ArgumentParser(description="Convert data_slim OMOMO sequences to corrected SMPL-X StaCOM annotations.")
    parser.add_argument("--source-dir", type=Path, default=raw_root)
    parser.add_argument("--output-dir", type=Path, default=processed_root / "omomo_smplx_corrected_120")
    parser.add_argument("--window", type=int, default=120)
    parser.add_argument("--train-stride", type=int, default=60)
    parser.add_argument("--test-stride", type=int, default=120)
    parser.add_argument("--scale-decimals", type=int, default=4)
    parser.add_argument("--minimum-length", type=int, default=30)
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def window_starts(length, window, stride):
    if length <= window:
        return [0]
    starts = list(range(0, length - window + 1, stride))
    tail = length - window
    if starts[-1] != tail:
        starts.append(tail)
    return starts


def mesh_variant(source_dir, mesh_dir, obj_name, scale, scale_decimals, cache):
    rounded_scale = round(float(scale), scale_decimals)
    key = (obj_name, rounded_scale)
    if key in cache:
        return cache[key]
    source_path = source_dir / "captured_objects" / f"{obj_name}_cleaned_simplified.obj"
    if not source_path.exists():
        raise FileNotFoundError(source_path)
    filename = f"{obj_name}_s{rounded_scale:.{scale_decimals}f}.obj"
    output_path = mesh_dir / filename
    if not output_path.exists():
        mesh = trimesh.load(source_path, force="mesh", process=False)
        mesh.apply_scale(rounded_scale)
        mesh.export(output_path)
    relative = f"mesh/{filename}"
    cache[key] = relative
    return relative


def convert_sequence(source, source_index, source_dir, mesh_dir, scale_decimals, mesh_cache, smplx, device):
    sequence_name = str(source["seq_name"])
    obj_name = sequence_name.split("_")[1]
    if obj_name in {"mop", "vacuum"}:
        return None, "two_part_object"
    length = int(np.asarray(source["trans"]).shape[0])
    root_orient = np.asarray(source["root_orient"], dtype=np.float32)
    root_rotation = Rotation.from_rotvec(root_orient.astype(np.float64)).as_matrix()
    converted_root = Rotation.from_matrix(np.einsum("ij,tjk->tik", Z_UP_TO_Y_UP, root_rotation)).as_rotvec().astype(np.float32)
    pose_body = np.asarray(source["pose_body"], dtype=np.float32).reshape(length, 63)
    pose72 = np.concatenate([converted_root, pose_body, np.zeros((length, 6), dtype=np.float32)], axis=1)
    betas10 = np.asarray(source["betas"], dtype=np.float32).reshape(-1, 16)[0, :10]
    raw_translation = np.asarray(source["trans"], dtype=np.float32).reshape(length, 3)
    with torch.no_grad():
        template_joint = smplx(
            torch.from_numpy(betas10[None]).to(device),
            torch.zeros((1, 72), dtype=torch.float32, device=device),
            torch.zeros((1, 3), dtype=torch.float32, device=device),
            joints_only=True,
        )[0, 0].detach().cpu().numpy()
    source_pelvis = raw_translation + template_joint[None]
    converted_pelvis = np.einsum("ij,tj->ti", Z_UP_TO_Y_UP, source_pelvis)
    smplx_translation = converted_pelvis - template_joint[None]
    trans2joint = np.asarray(source["trans2joint"], dtype=np.float32).reshape(3)
    obj_rotation = np.einsum("ij,tjk->tik", Z_UP_TO_Y_UP, np.asarray(source["obj_rot"], dtype=np.float32).reshape(length, 3, 3))
    obj_translation = np.einsum("ij,tj->ti", Z_UP_TO_Y_UP, np.asarray(source["obj_trans"], dtype=np.float32).reshape(length, 3))
    if not np.isfinite(obj_rotation).all() or not np.isfinite(obj_translation).all():
        return None, "invalid_object_pose_values"
    orth_error = np.max(np.abs(np.matmul(obj_rotation.transpose(0, 2, 1), obj_rotation) - np.eye(3)), axis=(1, 2))
    determinants = np.linalg.det(obj_rotation)
    if np.max(orth_error) > 1e-3 or np.any(determinants <= 0.0):
        return None, "invalid_object_rotation"
    obj_scale = np.asarray(source["obj_scale"], dtype=np.float32).reshape(length)
    # Some OMOMO sequences contain trailing zero scales for frames where the
    # object annotation is missing.  Those are invalid geometry values, not a
    # real object shrinking to zero.  Never include them in the mesh scale.
    valid_scale = obj_scale[np.isfinite(obj_scale) & (obj_scale > 1e-6)]
    if valid_scale.size == 0:
        return None, "no_valid_object_scale"
    # Preserve the established per-sequence mean-scale convention, but compute
    # it only from valid frames so missing zero values cannot shrink the mesh.
    sequence_scale = float(np.mean(valid_scale))
    obj_relative = mesh_variant(source_dir, mesh_dir, obj_name, sequence_scale, scale_decimals, mesh_cache)
    gender_name = str(source["gender"]).lower()
    gender = 0 if gender_name.startswith("f") else 1 if gender_name.startswith("m") else -1
    frames = []
    for frame_index in range(length):
        object_pose = np.eye(4, dtype=np.float32)
        object_pose[:3, :3] = obj_rotation[frame_index]
        object_pose[:3, 3] = obj_translation[frame_index]
        frames.append({
            "img_path": "",
            "h_w": [1080, 1920],
            "obj_pose": object_pose,
            "person1": {
                "pose": pose72[frame_index],
                "betas": betas10,
                "trans": smplx_translation[frame_index],
                "gender": gender,
            },
        })
    meta = {
        "obj_path": obj_relative,
        "seq_name": sequence_name,
        "source_index": int(source_index),
        "source_length": length,
        "coordinate_system": "y_up_converted_from_source_z_up",
        "human_translation_semantics": "smplx_model_translation_preserving_rigidly_rotated_pelvis",
        "trans2joint": trans2joint,
        "object_scale_mean": float(np.mean(valid_scale)),
        "object_scale_median": sequence_scale,
        "object_scale_std": float(np.std(valid_scale)),
        "object_scale_invalid_frames": int(length - valid_scale.size),
    }
    return {"meta": meta, "frames": frames}, None


def convert_split(split, source_dir, output_dir, window, stride, scale_decimals, minimum_length, mesh_cache, smplx, device):
    source_path = source_dir / f"{split}_diffusion_manip_seq_joints24.p"
    source_data = joblib.load(source_path)
    source_items = source_data.items() if isinstance(source_data, dict) else enumerate(source_data)
    mesh_dir = output_dir / "mesh"
    annot_dir = output_dir / "annot"
    mesh_dir.mkdir(parents=True, exist_ok=True)
    annot_dir.mkdir(parents=True, exist_ok=True)
    converted = []
    skipped = []
    source_sequences = 0
    for source_index, source in tqdm(list(source_items), desc=f"Convert {split}"):
        source_sequences += 1
        sequence, reason = convert_sequence(source, source_index, source_dir, mesh_dir, scale_decimals, mesh_cache, smplx, device)
        if sequence is None:
            skipped.append({"source_index": int(source_index), "seq_name": str(source.get("seq_name", "")), "reason": reason})
            continue
        starts = window_starts(len(sequence["frames"]), window, stride)
        kept_window_index = 0
        for start in starts:
            end = min(start + window, len(sequence["frames"]))
            if end - start < minimum_length:
                skipped.append({"source_index": int(source_index), "seq_name": sequence["meta"]["seq_name"], "reason": "shorter_than_minimum", "length": end - start})
                continue
            meta = dict(sequence["meta"])
            meta.update({"window": kept_window_index, "source_start": start, "source_end": end})
            converted.append({"meta": meta, "frames": sequence["frames"][start:end]})
            kept_window_index += 1
    output_path = annot_dir / f"{split}.pkl"
    joblib.dump(converted, output_path, compress=3)
    lengths = np.asarray([len(sequence["frames"]) for sequence in converted], dtype=np.int32)
    summary = {
        "split": split,
        "source_file": str(source_path),
        "source_sequences": source_sequences,
        "converted_windows": len(converted),
        "window": window,
        "stride": stride,
        "minimum_length": minimum_length,
        "min_window_length": int(lengths.min()) if lengths.size else 0,
        "max_window_length": int(lengths.max()) if lengths.size else 0,
        "short_windows": int((lengths < window).sum()) if lengths.size else 0,
        "skipped_sequences": len(skipped),
        "output": str(output_path),
    }
    (output_dir / f"{split}_conversion_summary.json").write_text(json.dumps({"summary": summary, "skipped": skipped}, indent=2, ensure_ascii=False, default=lambda value: value.tolist() if isinstance(value, np.ndarray) else value), encoding="utf-8")
    return summary


def main():
    args = parse_args()
    source_dir = args.source_dir.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    repo_root = ROOT
    os.chdir(repo_root)
    sys.path.insert(0, str(repo_root))
    from utils.smpl_torch_batch import SMPLXModel

    device = torch.device(args.device)
    smplx = SMPLXModel(device=device, model_path=str(DATA_FOLDER / "SMPLX_NEUTRAL.pkl"), data_type=torch.float32)
    smplx.eval()
    mesh_cache = {}
    summaries = [
        convert_split("train", source_dir, output_dir, args.window, args.train_stride, args.scale_decimals, args.minimum_length, mesh_cache, smplx, device),
        convert_split("test", source_dir, output_dir, args.window, args.test_stride, args.scale_decimals, args.minimum_length, mesh_cache, smplx, device),
    ]
    stats_source = source_dir / f"min_max_mean_std_data_window_{args.window}_cano_joints24.p"
    if stats_source.exists():
        shutil.copy2(stats_source, output_dir / stats_source.name)
    metadata = {
        "source_dir": str(source_dir),
        "output_dir": str(output_dir),
        "coordinate_system": "source z-up rigidly converted to StaCOM y-up",
        "human_translation": "model-aware SMPL-X translation preserving the rigidly rotated pelvis",
        "object_transform": "Z_UP_TO_Y_UP @ raw obj_rot and obj_trans",
        "mesh_scale": f"per-sequence mean obj_scale rounded to {args.scale_decimals} decimals",
        "betas": "first 10 of source 16",
        "pose": "root_orient + 21 body joints + two zero SMPL padding joints",
        "splits": summaries,
    }
    (output_dir / "conversion_metadata.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(metadata, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
