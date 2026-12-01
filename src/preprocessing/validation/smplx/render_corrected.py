import argparse
import json
import os
import sys
from pathlib import Path
from mix.paths import ROOT

os.environ.setdefault("PYOPENGL_PLATFORM", "egl")

import cv2
import joblib
import numpy as np
import torch
import trimesh
from scipy.spatial import cKDTree

from preprocessing.validation.smplx.render_original import add_mesh, compose_gallery, render_validation_frame


def parse_args():
    script_dir = ROOT / 'data/smplx'
    repo_root = ROOT
    parser = argparse.ArgumentParser(description="Render pelvis-aligned SMPL-X motion with palm contact GT.")
    parser.add_argument("--repo-root", type=Path, default=repo_root)
    parser.add_argument("--dataset-dir", type=Path, default=repo_root / "data/omomo_stacom_test")
    parser.add_argument("--cache-root", type=Path, default=script_dir / "cache/test/contacts_10cm")
    parser.add_argument("--seq-index", type=int, default=810)
    parser.add_argument("--threshold-cm", type=float, default=10.0)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output-dir", type=Path, default=script_dir / "smplx_gt_motion_validation")
    return parser.parse_args()


def annotate_smplx(image, frame_index, view_name, overlay, distances, valid):
    image = image.copy()
    title = f"Frame {frame_index:03d} | {view_name} | {'SMPL-X + palm GT' if overlay else 'Pelvis-aligned SMPL-X motion'}"
    cv2.putText(image, title, (20, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.68, (25, 25, 25), 2, cv2.LINE_AA)
    if overlay:
        cv2.putText(image, f"Left palm  distance={distances[0] * 100:6.2f} cm  valid={int(valid[0])}", (20, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.57, (190, 35, 35), 2, cv2.LINE_AA)
        cv2.putText(image, f"Right palm distance={distances[1] * 100:6.2f} cm  valid={int(valid[1])}", (20, 92), cv2.FONT_HERSHEY_SIMPLEX, 0.57, (35, 70, 190), 2, cv2.LINE_AA)
    return image


def main():
    args = parse_args()
    repo_root = args.repo_root.resolve()
    dataset_dir = args.dataset_dir.resolve()
    cache_root = args.cache_root.resolve()
    output_dir = args.output_dir.resolve()
    frames_dir = output_dir / "frames"
    keyframes_dir = output_dir / "keyframes"
    frames_dir.mkdir(parents=True, exist_ok=True)
    keyframes_dir.mkdir(parents=True, exist_ok=True)
    os.chdir(repo_root)
    sys.path.insert(0, str(repo_root))

    from utils.renderer_moderngl import Renderer_HOI
    from utils.smpl_torch_batch import SMPLXModel
    from utils.video_processing import generate_mp4

    sequences = joblib.load(dataset_dir / "annot/test.pkl")
    sequence = sequences[args.seq_index]
    frames = sequence["frames"]
    people = [frame["person1"] for frame in frames]
    poses = np.stack([np.asarray(person["pose"], dtype=np.float32) for person in people])
    betas = np.stack([np.asarray(person["betas"], dtype=np.float32) for person in people])
    pelvis = np.stack([np.asarray(person["trans"], dtype=np.float32) for person in people])
    trajectory = np.stack([np.asarray(frame["obj_pose"], dtype=np.float32).reshape(4, 4) for frame in frames])
    device = torch.device(args.device)
    model = SMPLXModel(device=device, model_path=str(repo_root / "data/SMPLX_NEUTRAL.pkl"), data_type=torch.float32)
    pose_tensor = torch.from_numpy(poses).to(device)
    beta_tensor = torch.from_numpy(betas).to(device)
    pelvis_tensor = torch.from_numpy(pelvis).to(device)
    with torch.no_grad():
        zero_vertices, _ = model(beta_tensor, pose_tensor, torch.zeros_like(pelvis_tensor), halpe=True)
        zero_joints = model(beta_tensor, pose_tensor, torch.zeros_like(pelvis_tensor), joints_only=True)
        shift = pelvis_tensor - zero_joints[:, 0]
        body_vertices = zero_vertices + shift[:, None, :]
        palms = zero_joints[:, [28, 43]] + shift[:, None, :]
    body_vertices = body_vertices.cpu().numpy().astype(np.float32)
    palms = palms.cpu().numpy().astype(np.float32)
    pelvis_error = torch.linalg.norm(zero_joints[:, 0] + shift - pelvis_tensor, dim=-1).cpu().numpy()

    obj_path = dataset_dir / sequence["meta"]["obj_path"]
    object_mesh = trimesh.load(obj_path, force="mesh", process=False)
    object_local = np.asarray(object_mesh.vertices, dtype=np.float32)
    object_faces = np.asarray(object_mesh.faces, dtype=np.int32)
    object_world = np.einsum("tij,vj->tvi", trajectory[:, :3, :3], object_local) + trajectory[:, None, :3, 3]

    cache_path = cache_root / f"{obj_path.stem}_seq{args.seq_index:05d}.npz"
    with np.load(cache_path) as contact:
        gt_points = contact["points"][:, 0].astype(np.float32)
        gt_valid = contact["valid"][:, 0].astype(np.float32) > 0.5
        cached_distances = contact["distances"][:, 0].astype(np.float32)
        cached_indices = contact["indices"][:, 0].astype(np.int32)
        cached_palms = contact["palm_positions"][:, 0].astype(np.float32)

    local_palms = np.einsum("tji,thj->thi", trajectory[:, :3, :3], palms - trajectory[:, None, :3, 3])
    tree = cKDTree(object_local)
    recomputed_distances, recomputed_indices = tree.query(local_palms.reshape(-1, 3), k=1)
    recomputed_distances = recomputed_distances.reshape(len(frames), 2).astype(np.float32)
    recomputed_indices = recomputed_indices.reshape(len(frames), 2).astype(np.int32)
    recomputed_local_points = object_local[recomputed_indices]
    recomputed_points = np.einsum("tij,thj->thi", trajectory[:, :3, :3], recomputed_local_points) + trajectory[:, None, :3, 3]
    threshold_valid = recomputed_distances <= args.threshold_cm / 100

    all_vertices = np.concatenate([body_vertices.reshape(-1, 3), object_world.reshape(-1, 3)], axis=0)
    scene_min = all_vertices.min(axis=0)
    scene_max = all_vertices.max(axis=0)
    scene_center = (scene_min + scene_max) * 0.5
    scene_origin = np.array([scene_center[0], scene_min[1], scene_center[2]], dtype=np.float32)
    scene_extent = float(np.max(scene_max - scene_min))
    display_scale = 1.65 / max(scene_extent, 1e-6)
    floor_offset = np.array([0.0, 0.03, 0.0], dtype=np.float32)
    body_display = (body_vertices - scene_origin) * display_scale + floor_offset
    object_display = (object_world - scene_origin) * display_scale + floor_offset

    human_color = (0.68, 0.78, 0.68, 1.0)
    object_color = (0.62, 0.66, 0.76, 1.0)
    body_faces = np.asarray(model.faces, dtype=np.int32)
    keyframe_indices = [index for index in [0, 5, 8, 20, 36, 39, 50, 80, 100, 127] if index < len(frames)]
    composed_images = {}
    renderer = Renderer_HOI(focal_length=1000, center=[480, 360], img_w=960, img_h=720, use_interaction_color=False)

    try:
        for frame_index in range(len(frames)):
            base_meshes = []
            base_colors = []
            add_mesh(base_meshes, base_colors, body_display[frame_index], body_faces, human_color)
            add_mesh(base_meshes, base_colors, object_display[frame_index], object_faces, object_color)
            image = render_validation_frame(renderer, base_meshes, base_colors, annotate_smplx,
                                            frame_index, cached_distances[frame_index], gt_valid[frame_index])
            composed_images[frame_index] = image
            cv2.imwrite(str(frames_dir / f"frame_{frame_index:04d}.png"), cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
            if frame_index in keyframe_indices:
                cv2.imwrite(str(keyframes_dir / f"frame_{frame_index:04d}.png"), cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
    finally:
        renderer.delete()

    video_path = output_dir / "smplx_motion_vs_palm_gt.mp4"
    generate_mp4(str(frames_dir), str(video_path), output_fps=args.fps)
    compose_gallery(composed_images, keyframe_indices, output_dir / "keyframes_gallery.png")
    report = {
        "sequence_index": args.seq_index,
        "sequence_name": sequence["meta"].get("seq_name"),
        "body_model": "SMPLX_NEUTRAL.pkl",
        "reference_points": "native middle-finger base joints 28/43",
        "frames": len(frames),
        "contact_cache": str(cache_path),
        "threshold_cm": args.threshold_cm,
        "valid_percent": float(gt_valid.mean() * 100),
        "valid_percent_left": float(gt_valid[:, 0].mean() * 100),
        "valid_percent_right": float(gt_valid[:, 1].mean() * 100),
        "max_pelvis_alignment_error_cm": float(pelvis_error.max() * 100),
        "max_cached_vs_rendered_palm_error_cm": float(np.max(np.linalg.norm(cached_palms - palms, axis=-1)) * 100),
        "max_cached_vs_recomputed_distance_error_cm": float(np.max(np.abs(cached_distances - recomputed_distances)) * 100),
        "max_cached_vs_recomputed_point_error_cm": float(np.max(np.linalg.norm(gt_points - recomputed_points, axis=-1)) * 100),
        "cached_vs_recomputed_index_match_percent": float((cached_indices == recomputed_indices).mean() * 100),
        "cached_vs_threshold_valid_match_percent": float((gt_valid == threshold_valid).mean() * 100),
        "video": str(video_path),
        "gallery": str(output_dir / "keyframes_gallery.png"),
    }
    (output_dir / "validation_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    markdown = [
        "# SMPL-X 动作与掌心候选 GT 可视化检查",
        "",
        f"- 序列：`{report['sequence_name']}`（test index {args.seq_index}）",
        "- 人体模型：`data/SMPLX_NEUTRAL.pkl`",
        "- 手部参考点：SMPL-X native joint 28/43（左右中指根，近似掌心）",
        f"- 左掌 valid 比例：{report['valid_percent_left']:.2f}%",
        f"- 右掌 valid 比例：{report['valid_percent_right']:.2f}%",
        f"- 缓存与重新计算 valid 一致率：{report['cached_vs_threshold_valid_match_percent']:.2f}%",
        f"- 最近顶点 index 一致率：{report['cached_vs_recomputed_index_match_percent']:.2f}%",
        f"- 接触点最大重算误差：{report['max_cached_vs_recomputed_point_error_cm']:.6f} cm",
        "",
        "## 画面布局",
        "",
        "- 左上：骨盆对齐后的 SMPL-X 动作正面",
        "- 右上：SMPL-X 动作正面与左右掌 GT 距离",
        "- 左下：骨盆对齐后的 SMPL-X 动作侧面",
        "- 右下：SMPL-X 动作侧面与左右掌 GT 距离",
        "",
        "该版本是候选伪 GT 可视化，不代表已经确认比原 SMPL 手腕 GT 更准确。",
        "",
    ]
    (output_dir / "SMPL-X动作与掌心候选GT检查报告.md").write_text("\n".join(markdown), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
