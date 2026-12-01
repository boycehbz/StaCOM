"""修正SMPL-X运动数据集 - 适配固定点接触模型。

关键特性：
1. 使用 data/smplx/omomo_smplx_corrected_120/ 数据
2. 使用 data/smplx/cache_corrected_5cm/ 接触cache
3. 接触点基于SMPL-X掌心关节28/43（5cm阈值）
4. 物体点输入为6D（xyz + normal），不含affordance
5. 完全解耦，不依赖旧的datasets/intervae_data.py
"""
import hashlib
import os
import sys
from pathlib import Path

import joblib
import numpy as np
import torch
import trimesh
from torch.utils.data import Dataset

from utils.smpl_torch_batch import SMPLXModel
from preprocessing.omomo.coordinates import pose_to_object_relative, translation_to_object_relative


SMPLX_BODY_POSE_DIM = 22 * 3  # global_orient + 21 body joints


class CorrectedMotionDataset(Dataset):
    """修正SMPL-X运动数据集。

    参数:
        data_root: 修正数据根目录，如 'data/smplx/omomo_smplx_corrected_120'
        cache_root: 修正cache根目录，如 'data/smplx/cache_corrected_5cm'
        split: 'train' 或 'test'
        frame_length: 序列窗口长度，默认120
        stride: 训练时滑窗步长，默认60（test时自动为frame_length）
    """

    def __init__(
        self,
        data_root,
        cache_root,
        split='train',
        frame_length=120,
        stride=None,
        device='cpu',
    ):
        self.data_root = Path(data_root)
        self.cache_root = Path(cache_root)
        self.split = split
        self.frame_length = frame_length
        self.device = device

        # 训练时stride小，测试时stride=frame_length不重叠
        if stride is None:
            self.stride = 60 if split == 'train' else frame_length
        else:
            self.stride = stride

        # 加载annotation
        annot_file = self.data_root / 'annot' / f'{split}.pkl'
        if not annot_file.exists():
            raise FileNotFoundError(f"Annotation file not found: {annot_file}")
        self.sequences = joblib.load(annot_file)

        # 检查cache目录
        self.contact_dir = self.cache_root / split / 'contacts_5cm'
        self.affordance_dir = self.cache_root / split / 'affordance'
        if not self.contact_dir.is_dir():
            raise FileNotFoundError(f"Contact cache not found: {self.contact_dir}")

        # BPS基点（与contact_model_fixed保持一致）
        self.bps_basis = self._make_bps_basis()

        # 缓存
        self.mesh_cache = {}
        self.feature_cache = {}
        self.contact_cache = {}
        self._smpl = None

        # 构建窗口索引
        self.windows = self._build_windows()

        print(f"[Dataset] {split} loaded: {len(self.sequences)} sequences, {len(self.windows)} windows")

    @staticmethod
    def _make_bps_basis(n_points=1024, seed=42):
        """生成BPS基点（球面均匀采样）。"""
        rng = np.random.default_rng(seed)
        directions = rng.normal(size=(n_points, 3)).astype(np.float32)
        directions /= np.maximum(np.linalg.norm(directions, axis=1, keepdims=True), 1e-8)
        radii = rng.random(n_points).astype(np.float32) ** (1.0 / 3.0)
        return directions * radii[:, None]

    def _build_windows(self):
        """构建窗口索引列表。"""
        windows = []
        for seq_idx, seq in enumerate(self.sequences):
            frames = seq.get('frames', seq) if isinstance(seq, dict) else seq
            seq_len = len(frames)

            if seq_len < 30:  # 跳过太短的序列
                continue

            if seq_len <= self.frame_length:
                # 短序列：单个窗口，从0开始
                windows.append((seq_idx, 0, seq_len))
            else:
                # 长序列：滑窗
                for start in range(0, seq_len - self.frame_length + 1, self.stride):
                    windows.append((seq_idx, start, self.frame_length))

        return windows

    def _load_mesh(self, obj_rel_path):
        """加载物体mesh。"""
        if not obj_rel_path:
            return None

        if obj_rel_path in self.mesh_cache:
            return self.mesh_cache[obj_rel_path]

        obj_path = self.data_root / obj_rel_path
        if not obj_path.exists():
            return None

        mesh = trimesh.load(str(obj_path), force='mesh')
        self.mesh_cache[obj_rel_path] = mesh
        return mesh

    def _get_object_features(self, obj_rel_path):
        if obj_rel_path not in self.feature_cache:
            from mix.touch.conditioning import build_fixed_condition
            d=build_fixed_condition(self._load_mesh(obj_rel_path),np.eye(4,dtype=np.float32)[None],seed=42)
            self.feature_cache[obj_rel_path]={'bps':d['obj_bps'][0],
                'points':d['obj_points'][0,:,:3],'normals':d['obj_points'][0,:,3:]}
        return self.feature_cache[obj_rel_path]


    def _load_contact_cache(self, seq_idx, obj_rel_path):
        """加载接触cache（5cm阈值）。"""
        cache_key = (seq_idx, obj_rel_path)
        if cache_key in self.contact_cache:
            return self.contact_cache[cache_key]

        # 根据物体名和序列索引构建cache文件名
        if not obj_rel_path:
            obj_name = 'noobj'
        else:
            obj_name = Path(obj_rel_path).stem

        cache_file = self.contact_dir / f"{obj_name}_seq{seq_idx:05d}.npz"

        with np.load(cache_file, allow_pickle=False) as data:
            contact_data = {k: data[k].astype(np.float32) for k in ('points','normals','valid')}

        self.contact_cache[cache_key] = contact_data
        return contact_data

    def _get_smpl_model(self):
        if self._smpl is None:
            from mix.paths import DATA_FOLDER
            self._smpl = SMPLXModel(device=torch.device("cpu"), model_path=str(DATA_FOLDER / 'SMPLX_NEUTRAL.pkl'))
        return self._smpl

    def __len__(self):
        return len(self.windows)

    def object_inputs(self, obj_rel_path, obj_poses, actual_len):
        """Deterministic object inputs, also used by the compact window cache."""
        features = self._get_object_features(obj_rel_path)
        bps = np.tile(features['bps'][None, :], (self.frame_length, 1))
        points = np.zeros((self.frame_length, 1024, 6), dtype=np.float32)
        for t in range(actual_len):
            R = obj_poses[t, :3, :3]
            world_points = (R @ features['points'].T).T + obj_poses[t, :3, 3]
            normals = (R @ features['normals'].T).T
            normals = normals / (np.linalg.norm(normals, axis=1, keepdims=True) + 1e-8)
            points[t] = np.concatenate([world_points, normals], axis=1)
        return bps, points

    def __getitem__(self, idx):
        seq_idx, start, window_len = self.windows[idx]
        seq = self.sequences[seq_idx]

        # 解析序列元数据
        if isinstance(seq, dict):
            meta = seq.get('meta', {})
            frames = seq['frames']
        else:
            meta = {}
            frames = seq

        obj_rel_path = meta.get('obj_path', '')

        # 提取窗口
        window_frames = frames[start:start + window_len]
        actual_len = len(window_frames)

        # 初始化数组
        T = self.frame_length
        poses = np.zeros((T, 1, SMPLX_BODY_POSE_DIM), dtype=np.float32)
        shapes = np.zeros((T, 1, 10), dtype=np.float32)
        trans = np.zeros((T, 1, 3), dtype=np.float32)
        obj_poses = np.zeros((T, 4, 4), dtype=np.float32)
        obj_poses[:, 3, 3] = 1.0  # 默认单位矩阵
        valids = np.zeros((T, 1), dtype=np.float32)

        # 填充实际数据
        for t, frame in enumerate(window_frames):
            obj_poses[t] = frame.get('obj_pose', np.eye(4, dtype=np.float32))

            # 假设单人数据，取第一个人
            person_keys = [k for k in frame.keys() if k not in ['img_path', 'h_w', 'obj_pose']]
            if person_keys:
                person_data = frame[person_keys[0]]
                pose_raw = np.array(person_data['pose'], dtype=np.float32).reshape(-1)
                if pose_raw.size < SMPLX_BODY_POSE_DIM:
                    raise ValueError(
                        f"SMPL-X pose must contain at least {SMPLX_BODY_POSE_DIM} values, "
                        f"got {pose_raw.size}"
                    )
                # The source conversion stores six legacy padding values after
                # the SMPL-X root + 21 body joints. They are not SMPL-X pose.
                poses[t, 0] = pose_raw[:SMPLX_BODY_POSE_DIM]
                shapes[t, 0] = np.array(person_data['betas'], dtype=np.float32).reshape(10)
                trans[t, 0] = np.array(person_data['trans'], dtype=np.float32).reshape(3)
                valids[t, 0] = 1.0

        # Convert human translation to the current object frame. SMPL-X transl
        # rotates around its canonical pelvis, so the pelvis correction is
        # required for this to remain a rigid coordinate transform.
        pelvis = np.zeros((actual_len, 3), dtype=np.float32)
        with torch.no_grad():
            smpl = self._get_smpl_model()
            zero_pose = torch.zeros((actual_len, SMPLX_BODY_POSE_DIM), dtype=torch.float32)
            shape_t = torch.from_numpy(shapes[:actual_len]).reshape(-1, 10)
            pelvis[:] = smpl(
                shape_t, zero_pose, torch.zeros((actual_len, 3)), joints_only=True
            )[:, 0].numpy()
        for t in range(actual_len):
            trans[t, 0] = translation_to_object_relative(
                trans[t, 0], obj_poses[t], pelvis[t]
            )
            poses[t, 0] = pose_to_object_relative(poses[t, 0], obj_poses[t])

        # 物体特征
        obj_bps, obj_points = self.object_inputs(obj_rel_path, obj_poses, actual_len)

        # 接触数据
        contact_data = self._load_contact_cache(seq_idx, obj_rel_path)
        contact_points = contact_data['points'][start:start + window_len]  # (actual_len,1,2,3)
        contact_normals = contact_data['normals'][start:start + window_len]
        contact_valid = contact_data['valid'][start:start + window_len]

        contact_points_pad = np.zeros((T, 1, 2, 3), dtype=np.float32)
        contact_normals_pad = np.zeros((T, 1, 2, 3), dtype=np.float32)
        contact_valid_pad = np.zeros((T, 1, 2), dtype=np.float32)

        contact_points_pad[:actual_len] = contact_points
        contact_normals_pad[:actual_len] = contact_normals
        contact_valid_pad[:actual_len] = contact_valid

        # Contact targets use the same object-relative frame as human translation.
        for t in range(actual_len):
            R = obj_poses[t, :3, :3]
            t_vec = obj_poses[t, :3, 3]
            contact_points_pad[t] = np.einsum(
                'ij,ahj->ahi', R.T, contact_points_pad[t] - t_vec
            )
            contact_normals_pad[t] = np.einsum(
                'ij,ahj->ahi', R.T, contact_normals_pad[t]
            )

        # 帧有效性标记
        frame_valid = np.zeros((T,), dtype=np.float32)
        frame_valid[:actual_len] = 1.0

        # SMPL-X Halpe 26-joint xyz auxiliary target, in the same object frame.
        # The model predicts this complete 78-D block; it is not padding.
        with torch.no_grad():
            smpl = self._get_smpl_model()
            pose_t = torch.from_numpy(poses[:actual_len]).reshape(-1, SMPLX_BODY_POSE_DIM)
            shape_t = torch.from_numpy(shapes[:actual_len]).reshape(-1, 10)
            trans_t = torch.from_numpy(trans[:actual_len]).reshape(-1, 3)
            _, joints = smpl(shape_t, pose_t, trans_t, halpe=True)
            joints = joints.reshape(actual_len, 26, 3).numpy()
        joints_aux = np.zeros((T, 26, 3), dtype=np.float32)
        joints_aux[:actual_len] = joints

        # 转为torch
        sample = {
            'pose': torch.from_numpy(poses),  # (T,1,66), SMPL-X root + 21 body joints
            'betas': torch.from_numpy(shapes),  # (T,1,10)
            'trans': torch.from_numpy(trans),  # (T,1,3) object-relative
            'joints': torch.from_numpy(joints_aux),  # (T,26,3) Halpe SMPL-X auxiliary target
            'obj_pose': torch.from_numpy(obj_poses),  # (T,4,4)
            'obj_bps': torch.from_numpy(obj_bps),  # (T,1024)
            'obj_points': torch.from_numpy(obj_points),  # (T,N,6)
            'contact_points': torch.from_numpy(contact_points_pad),  # (T,1,2,3)
            'contact_normals': torch.from_numpy(contact_normals_pad),  # (T,1,2,3)
            'contact_valid': torch.from_numpy(contact_valid_pad),  # (T,1,2)
            'valid': torch.from_numpy(valids),  # (T,1)
            'frame_valid': torch.from_numpy(frame_valid),  # (T,)
            'seq_idx': seq_idx,
            'window_start': start,
        }

        return sample
