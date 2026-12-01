from __future__ import print_function, absolute_import

import numpy as np

import torch

from torch.nn import Module

import os

from mix.paths import halpe_regressor_path
from utils.smplx.body_models import SMPLX

class SMPLXModel(Module):
    def __init__(self, device=torch.device('cpu'), model_path='./SMPL_NEUTRAL.pkl',
                 data_type=torch.float32, simplify=False):
        super(SMPLXModel, self).__init__()
        self.model_type = 'smplx'
        self.model = SMPLX(model_path, ext='pkl').to(device)
        self.faces = self.model.faces
        self.register_buffer('_halpe_regressor', None, persistent=False)

    @property
    def joint_regressor_halpe(self):
        if self._halpe_regressor is None:
            matrix = np.load(halpe_regressor_path())
            self._halpe_regressor = torch.from_numpy(matrix).to(self.model.v_template)
        return self._halpe_regressor

    def forward(self, betas, thetas, trans, gR=None, halpe=False, joints_only=False):
        betas = betas
        global_orient = thetas[:,:3]
        body_pose = thetas[:,3:66]
        transl = trans
        if joints_only:
            output = self.model(betas, global_orient, body_pose, 
                              transl=transl, return_verts=False)
            joints = output.joints
            return joints
        else:
            output = self.model(betas, global_orient, body_pose, transl=transl)

            if halpe:
                joints = self.joint_regressor_halpe @ output.vertices
            else:
                joints = output.joints

            return output.vertices, joints

    def write_obj(self, verts, file_name):
        os.makedirs(os.path.dirname(file_name), exist_ok=True)
        with open(file_name, 'w') as fp:
            for v in verts:
                fp.write('v %f %f %f\n' % (v[0], v[1], v[2]))
            for f in self.model.faces + 1:
                fp.write('f %d %d %d\n' % (f[0], f[1], f[2]))
