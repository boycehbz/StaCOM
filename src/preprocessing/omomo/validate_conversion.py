import argparse
import json
import os
import sys
from pathlib import Path
from mix.paths import ROOT, omomo_raw_folder

os.environ.setdefault("PYOPENGL_PLATFORM", "egl")

import cv2
import joblib
import numpy as np
import torch
import trimesh
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from preprocessing.omomo.convert_smplx import Z_UP_TO_Y_UP
from preprocessing.validation.smplx.render_original import add_mesh, compose_gallery, render_validation_frame


def parse_args():
    raw_root = omomo_raw_folder()
    processed_root = ROOT / 'data/smplx'
    repo_root = ROOT
    parser = argparse.ArgumentParser(description="Validate corrected data_slim SMPL-X conversion with a suitcase sequence.")
    parser.add_argument("--repo-root", type=Path, default=repo_root)
    parser.add_argument("--source-dir", type=Path, default=raw_root)
    parser.add_argument("--dataset-dir", type=Path, default=processed_root / "omomo_smplx_corrected_120")
    parser.add_argument("--sequence-name", default="sub17_suitcase_013")
    parser.add_argument("--threshold-cm", type=float, default=5.0)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output-dir", type=Path, default=processed_root / "corrected_conversion_validation")
    return parser.parse_args()


def annotate(image, frame_index, view_name, overlay, distances, valid):
    image = image.copy()
    title = f"Frame {frame_index:03d} | {view_name} | {'Corrected SMPL-X + palm distance' if overlay else 'Corrected SMPL-X conversion'}"
    cv2.putText(image, title, (20, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (25, 25, 25), 2, cv2.LINE_AA)
    if overlay:
        cv2.putText(image, f"Left palm  {distances[0] * 100:6.2f} cm  valid@5cm={int(valid[0])}", (20, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (190, 35, 35), 2, cv2.LINE_AA)
        cv2.putText(image, f"Right palm {distances[1] * 100:6.2f} cm  valid@5cm={int(valid[1])}", (20, 92), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (35, 70, 190), 2, cv2.LINE_AA)
    return image


def main():
    args = parse_args()
    repo_root = args.repo_root.resolve()
    source_dir = args.source_dir.resolve()
    dataset_dir = args.dataset_dir.resolve()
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

    converted = joblib.load(dataset_dir / "annot/test.pkl")
    matches = [sequence for sequence in converted if sequence["meta"].get("seq_name") == args.sequence_name and sequence["meta"].get("window") == 0]
    if len(matches) != 1:
        raise ValueError(f"Expected one converted window, found {len(matches)}")
    sequence = matches[0]
    source_data = joblib.load(source_dir / "test_diffusion_manip_seq_joints24.p")
    source_matches = [value for value in source_data.values() if value["seq_name"] == args.sequence_name]
    if len(source_matches) != 1:
        raise ValueError(f"Expected one source sequence, found {len(source_matches)}")
    source = source_matches[0]
    frames = sequence["frames"]
    people = [frame["person1"] for frame in frames]
    poses = np.stack([np.asarray(person["pose"], dtype=np.float32) for person in people])
    betas = np.stack([np.asarray(person["betas"], dtype=np.float32) for person in people])
    translations = np.stack([np.asarray(person["trans"], dtype=np.float32) for person in people])
    trajectory = np.stack([np.asarray(frame["obj_pose"], dtype=np.float32).reshape(4, 4) for frame in frames])
    length = len(frames)
    device = torch.device(args.device)
    model = SMPLXModel(device=device, model_path=str(repo_root / "data/SMPLX_NEUTRAL.pkl"), data_type=torch.float32)
    with torch.no_grad():
        body_vertices, _ = model(torch.from_numpy(betas).to(device), torch.from_numpy(poses).to(device), torch.from_numpy(translations).to(device), halpe=True)
        native_joints = model(torch.from_numpy(betas).to(device), torch.from_numpy(poses).to(device), torch.from_numpy(translations).to(device), joints_only=True)
    body_vertices = body_vertices.cpu().numpy().astype(np.float32)
    palms = native_joints[:, [28, 43]].cpu().numpy().astype(np.float32)
    source_root = np.asarray(source["root_orient"][:length], dtype=np.float32)
    source_body_pose = np.asarray(source["pose_body"][:length], dtype=np.float32)
    source_pose = np.concatenate([source_root, source_body_pose, np.zeros((length, 6), dtype=np.float32)], axis=1)
    source_translation = np.asarray(source["trans"][:length], dtype=np.float32)
    with torch.no_grad():
        source_vertices, _ = model(torch.from_numpy(betas).to(device), torch.from_numpy(source_pose).to(device), torch.from_numpy(source_translation).to(device), halpe=True)
    expected_vertices = np.einsum("ij,tvj->tvi", Z_UP_TO_Y_UP, source_vertices.cpu().numpy().astype(np.float32))

    object_path = dataset_dir / sequence["meta"]["obj_path"]
    object_mesh = trimesh.load(object_path, force="mesh", process=False)
    object_local = np.asarray(object_mesh.vertices, dtype=np.float32)
    object_faces = np.asarray(object_mesh.faces, dtype=np.int32)
    object_world = np.einsum("tij,vj->tvi", trajectory[:, :3, :3], object_local) + trajectory[:, None, :3, 3]
    local_palms = np.einsum("tji,thj->thi", trajectory[:, :3, :3], palms - trajectory[:, None, :3, 3])
    distances, _ = cKDTree(object_local).query(local_palms.reshape(-1, 3), k=1)
    distances = distances.reshape(length, 2).astype(np.float32)
    valid = distances <= args.threshold_cm / 100

    all_vertices = np.concatenate([body_vertices.reshape(-1, 3), object_world.reshape(-1, 3)], axis=0)
    scene_min = all_vertices.min(axis=0)
    scene_max = all_vertices.max(axis=0)
    scene_center = (scene_min + scene_max) * 0.5
    scene_origin = np.array([scene_center[0], scene_min[1], scene_center[2]], dtype=np.float32)
    display_scale = 1.65 / max(float(np.max(scene_max - scene_min)), 1e-6)
    floor_offset = np.array([0.0, 0.03, 0.0], dtype=np.float32)
    body_display = (body_vertices - scene_origin) * display_scale + floor_offset
    object_display = (object_world - scene_origin) * display_scale + floor_offset

    human_color = (0.68, 0.78, 0.68, 1.0)
    object_color = (0.62, 0.66, 0.76, 1.0)
    body_faces = np.asarray(model.faces, dtype=np.int32)
    keyframes = [index for index in [0, 5, 10, 20, 36, 50, 80, 100, 119] if index < length]
    images = {}
    renderer = Renderer_HOI(focal_length=1000, center=[480, 360], img_w=960, img_h=720, use_interaction_color=False)
    try:
        for frame_index in range(length):
            base_meshes = []
            base_colors = []
            add_mesh(base_meshes, base_colors, body_display[frame_index], body_faces, human_color)
            add_mesh(base_meshes, base_colors, object_display[frame_index], object_faces, object_color)
            image = render_validation_frame(renderer, base_meshes, base_colors, annotate,
                                            frame_index, distances[frame_index], valid[frame_index])
            images[frame_index] = image
            cv2.imwrite(str(frames_dir / f"frame_{frame_index:04d}.png"), cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
            if frame_index in keyframes:
                cv2.imwrite(str(keyframes_dir / f"frame_{frame_index:04d}.png"), cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
    finally:
        renderer.delete()

    video_path = output_dir / "corrected_smplx_suitcase_alignment.mp4"
    generate_mp4(str(frames_dir), str(video_path), output_fps=args.fps)
    compose_gallery(images, keyframes, output_dir / "keyframes_gallery.png")
    source_root_matrix = Rotation.from_rotvec(source_root.astype(np.float64)).as_matrix()
    expected_root = Rotation.from_matrix(np.einsum("ij,tjk->tik", Z_UP_TO_Y_UP, source_root_matrix)).as_rotvec().astype(np.float32)
    source_obj_rotation = np.asarray(source["obj_rot"][:length], dtype=np.float32)
    source_obj_translation = np.asarray(source["obj_trans"][:length], dtype=np.float32).reshape(length, 3)
    expected_obj_rotation = np.einsum("ij,tjk->tik", Z_UP_TO_Y_UP, source_obj_rotation)
    expected_obj_translation = np.einsum("ij,tj->ti", Z_UP_TO_Y_UP, source_obj_translation)
    report = {
        "sequence_name": args.sequence_name,
        "frames": length,
        "coordinate_system": sequence["meta"]["coordinate_system"],
        "human_translation_semantics": sequence["meta"]["human_translation_semantics"],
        "max_root_orientation_conversion_error": float(np.max(np.abs(poses[:, :3] - expected_root))),
        "max_body_pose_copy_error": float(np.max(np.abs(poses[:, 3:66] - source_body_pose))),
        "max_rigidly_transformed_body_vertex_error_cm": float(np.max(np.linalg.norm(body_vertices - expected_vertices, axis=-1)) * 100),
        "max_object_rotation_conversion_error": float(np.max(np.abs(trajectory[:, :3, :3] - expected_obj_rotation))),
        "max_object_translation_conversion_error": float(np.max(np.abs(trajectory[:, :3, 3] - expected_obj_translation))),
        "left_palm_distance_median_cm": float(np.median(distances[:, 0]) * 100),
        "right_palm_distance_median_cm": float(np.median(distances[:, 1]) * 100),
        "left_valid_5cm_percent": float(valid[:, 0].mean() * 100),
        "right_valid_5cm_percent": float(valid[:, 1].mean() * 100),
        "video": str(video_path),
        "gallery": str(output_dir / "keyframes_gallery.png"),
    }
    (output_dir / "validation_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
