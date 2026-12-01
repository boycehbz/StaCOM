import torch

from torch import nn

class FixedContactModel(nn.Module):
    """固定接触点模型。

    输入：
        obj_bps    (B,T,1024)   物体形状指纹
        obj_pose   (B,T,4,4)    每帧物体位姿
        obj_points (B,T,N,6)    每帧表面点 [世界xyz, 世界normal]
        frame_valid (B,T)      帧有效性

    输出：
        pred_point_logits  (B,2,N)     1024 点的接触 logit
        pred_point_prob    (B,2,N)     sigmoid 概率
        pred_contact_points (B,T,1,2,3) 固定局部点转世界坐标
        pred_contact_logits (B,T,1,2)  逐帧 valid logit
        pred_contact_valid  (B,T,1,2)   sigmoid valid 概率
        fixed_local_point  (B,2,3)     预测的固定局部坐标
    """

    def __init__(
        self,
        bps_dim=1024,
        point_feat_dim=128,
        point_input_dim=6,
        hidden_dim=256,
        num_heads=8,
        num_layers=4,
        num_hands=2,
    ):
        super().__init__()
        self.num_hands = num_hands
        self.num_queries = num_hands

        # 位姿编码：12 维 (9 旋转 + 3 平移) → 256 维
        self.pose_proj = nn.Sequential(
            nn.LayerNorm(12),
            nn.Linear(12, hidden_dim),
            nn.GELU(),
        )
        # BPS 编码：1024 → 256
        self.bps_proj = nn.Sequential(
            nn.LayerNorm(bps_dim),
            nn.Linear(bps_dim, hidden_dim),
            nn.GELU(),
        )
        # 点编码：6 维 → 128 维
        self.point_mlp = nn.Sequential(
            nn.Linear(point_input_dim, point_feat_dim),
            nn.GELU(),
            nn.Linear(point_feat_dim, point_feat_dim),
            nn.GELU(),
        )
        # 点特征升维到 256
        self.point_context = nn.Sequential(
            nn.Linear(point_feat_dim, hidden_dim),
            nn.GELU(),
        )
        # 时序 Transformer
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=0.1,
            batch_first=True,
            activation='gelu',
        )
        self.temporal_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        # 手部 query
        self.query_embed = nn.Parameter(torch.randn(self.num_queries, hidden_dim) * 0.02)
        self.query_mlp = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
        )
        # 双手 cross-attention
        self.hand_cross_attn = nn.MultiheadAttention(
            embed_dim=hidden_dim, num_heads=num_heads, batch_first=True,
        )
        self.hand_norm = nn.LayerNorm(hidden_dim)
        # 点特征升维 + 点积
        self.point_to_hidden = nn.Sequential(
            nn.Linear(point_feat_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.point_residual = nn.Linear(point_feat_dim, hidden_dim)
        self.point_norm = nn.LayerNorm(hidden_dim)
        # valid head：逐帧每只手独立（用 encoded 帧特征 + query_feat 手部特征）
        self.valid_head = nn.Linear(hidden_dim * 2, 1)
        # 点积缩放和 bias
        self.logit_scale = 0.3
        self.point_bias = nn.Parameter(torch.tensor(-3.0))

    def _extract_object_pose_feature(self, obj_pose):
        """从 4x4 位姿矩阵提取 12 维 (9 旋转 + 3 平移)。"""
        rot = obj_pose[..., :3, :3].reshape(*obj_pose.shape[:2], 9)
        trans = obj_pose[..., :3, 3]
        return torch.cat([rot, trans], dim=-1)

    def forward(self, data, return_valid_features=False, detach_valid_inputs=False):
        obj_bps = data['obj_bps']       # (B,T,1024)
        obj_pose = data['obj_pose']     # (B,T,4,4)
        obj_points = data['obj_points']  # (B,T,N,6)
        frame_valid = data.get('frame_valid')

        B, T = obj_bps.shape[:2]
        N = obj_points.shape[2]

        # ---- 帧级编码 ----
        pose_feat = self.pose_proj(self._extract_object_pose_feature(obj_pose))  # (B,T,256)
        bps_feat = self.bps_proj(obj_bps)                                        # (B,T,256)
        frame_cond = pose_feat + bps_feat                                        # (B,T,256)

        # 点特征平均作为帧上下文
        point_feat = self.point_mlp(obj_points)  # (B,T,N,128)
        point_ctx = self.point_context(point_feat.mean(dim=2))  # (B,T,256)
        frame_tokens = frame_cond + point_ctx    # (B,T,256)

        # ---- 时序 Transformer ----
        if frame_valid is None:
            frame_valid = torch.ones((B, T), device=frame_tokens.device, dtype=torch.bool)
        else:
            frame_valid = frame_valid.to(frame_tokens.device)
            if frame_valid.ndim == 3:
                frame_valid = frame_valid.any(dim=-1)
            frame_valid = frame_valid > 0.5
        encoded = self.temporal_encoder(
            frame_tokens,
            src_key_padding_mask=~frame_valid,
        )
        encoded = encoded * frame_valid.unsqueeze(-1).to(encoded.dtype)

        # ---- 序列聚合：valid 帧平均 ----
        seq_feat = encoded.sum(dim=1) / frame_valid.sum(dim=1, keepdim=True).clamp(min=1)  # (B,256)

        # ---- 手部 query ----
        query = self.query_embed.view(1, self.num_queries, -1).expand(B, -1, -1)  # (B,2,256)
        seq_expand = seq_feat.unsqueeze(1).expand(-1, self.num_queries, -1)       # (B,2,256)
        query_feat = self.query_mlp(torch.cat([seq_expand, query], dim=-1))        # (B,2,256)

        # 双手 cross-attention
        qf_cross, _ = self.hand_cross_attn(query_feat, query_feat, query_feat)
        query_feat = query_feat + self.hand_norm(qf_cross)  # (B,2,256)

        # ---- 1024 点特征（用第一帧的局部坐标，所有帧相同） ----
        # obj_points 是世界坐标，用 obj_pose 转回局部
        R0 = obj_pose[:, 0, :3, :3]   # (B,3,3)
        t0 = obj_pose[:, 0, :3, 3]    # (B,3)
        world_xyz = obj_points[:, 0, :, :3]  # (B,N,3) 第一帧世界坐标
        local_xyz = torch.einsum('bdc,bnd->bnc', R0, world_xyz - t0.unsqueeze(1))  # (B,N,3) 局部坐标
        world_normal = obj_points[:, 0, :, 3:6]  # (B,N,3) 第一帧世界法向
        local_normal = torch.einsum('bdc,bnd->bnc', R0, world_normal)  # (B,N,3) 局部法向
        local_points_feat = torch.cat([local_xyz, local_normal], dim=-1)  # (B,N,6)

        point_feat_local = self.point_mlp(local_points_feat)  # (B,N,128)
        point_hidden = self.point_to_hidden(point_feat_local) + self.point_residual(point_feat_local)
        point_hidden = self.point_norm(point_hidden)  # (B,N,256)

        # ---- 点积：query_feat × point_hidden → 每点 logit ----
        pred_point_logits = torch.einsum(
            'bqh,bnh->bqn', query_feat, point_hidden
        ) * self.logit_scale + self.point_bias  # (B,2,N)

        # ---- 固定局部点：soft-argmax ----
        sharp_prob = torch.softmax(pred_point_logits / 0.1, dim=-1)  # (B,2,N)
        fixed_local_point = torch.einsum(
            'bqn,bnc->bqc', sharp_prob, local_xyz
        )  # (B,2,3) 局部坐标

        # ---- 转世界坐标：每帧用 obj_pose 转换 ----
        # world = R @ local + t
        R = obj_pose[:, :, :3, :3]   # (B,T,3,3)
        t = obj_pose[:, :, :3, 3]    # (B,T,3)
        flp = fixed_local_point.unsqueeze(1).expand(-1, T, -1, -1)  # (B,T,2,3)
        pred_world = torch.einsum('btdc,bthc->bthd', R, flp) + t.unsqueeze(2)  # (B,T,2,3)
        pred_contact_points = pred_world.unsqueeze(2)  # (B,T,1,2,3)

        # ---- valid head：逐帧每只手独立 ----
        # encoded: (B,T,256) 帧特征，query_feat: (B,2,256) 手部特征
        # 组合：每帧每只手 = [encoded[t], query[h]] → (B,T,2,512) → (B,T,2)
        T_enc = encoded.shape[1]
        # Validity may read global point features without training their source.
        valid_frame = encoded.detach() if detach_valid_inputs else encoded
        valid_hand = query_feat.detach() if detach_valid_inputs else query_feat
        valid_input = torch.cat([
            valid_frame.unsqueeze(2).expand(-1, -1, self.num_hands, -1),
            valid_hand.unsqueeze(1).expand(-1, T_enc, -1, -1),
        ], dim=-1)  # (B,T,2,512)
        valid_logits = self.valid_head(valid_input).squeeze(-1)  # (B,T,2)
        valid_logits = valid_logits.unsqueeze(2)  # (B,T,1,2)

        output = {
            'pred_point_logits': pred_point_logits,      # (B,2,N)
            'pred_point_prob': torch.sigmoid(pred_point_logits),
            'pred_contact_points': pred_contact_points,   # (B,T,1,2,3)
            'pred_contact_logits': valid_logits,          # (B,T,1,2)
            'pred_contact_valid': torch.sigmoid(valid_logits),
            'fixed_local_point': fixed_local_point,       # (B,2,3)
        }
        if return_valid_features:
            # Read-only feature taps; legacy weights and outputs remain compatible.
            output['valid_frame_features'] = encoded
            output['valid_hand_features'] = query_feat
            output['fixed_local_normal'] = torch.nn.functional.normalize(
                torch.einsum('bqn,bnc->bqc', sharp_prob, local_normal), dim=-1)
        return output
