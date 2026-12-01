"""Smooth fitted hand offsets, preserving recorded body/root trajectories."""
import torch
import torch.nn.functional as F
from utils.rotation_conversions import axis_angle_to_matrix,matrix_to_axis_angle


def smooth_offsets(pose,original_body,hand_mean,frame):
    B,T=pose.shape[:2]
    rotations=axis_angle_to_matrix(pose.reshape(B,T,52,3))
    base_body=axis_angle_to_matrix(original_body.reshape(B,T,22,3))
    base_hand=axis_angle_to_matrix(hand_mean.reshape(1,1,30,3)).expand(B,T,-1,-1,-1)
    base=torch.cat((base_body[:,:,20:22],base_hand),2)
    fitted=rotations[:,:,20:52]
    offset=matrix_to_axis_angle(fitted@base.transpose(-1,-2))
    # The fitted increments are bounded (< pi), so their Lie coordinates have
    # no wrap discontinuity. Recorded root/body rotations are never filtered.
    values=offset.flatten(2).transpose(1,2)
    valid=frame[:,None].expand_as(values)
    kernel=torch.tensor([1.,2.,3.,4.,3.,2.,1.],device=pose.device,dtype=pose.dtype)
    weights=kernel[None,None].expand(values.shape[1],1,-1)
    numerator=F.conv1d(F.pad(values*valid,(3,3),mode='replicate'),weights,groups=values.shape[1])
    denominator=F.conv1d(F.pad(valid,(3,3),mode='replicate'),weights,groups=values.shape[1]).clamp_min(1)
    smoothed=(numerator/denominator).transpose(1,2).reshape(B,T,32,3)
    result=pose.clone()
    result[...,60:]=matrix_to_axis_angle(axis_angle_to_matrix(smoothed)@base).flatten(2)
    return result
