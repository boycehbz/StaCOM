'''
 @FileName    : data_utils.py
 @EditTime    : 2021-12-22 16:20:19
 @Author      : Buzhen Huang
 @Email       : hbz@seu.edu.cn
 @Description :
'''
import numpy as np
import pybullet as p
from collections import namedtuple

StateVector = namedtuple('StateVector', [
    # Position
    'basePos',
    'baseOrn',

    'leftHipRot',      # 0
    'leftKneeRot',     # 1
    'leftAnkleRot',    # 2
    'rightHipRot',     # 3
    'rightKneeRot',    # 4
    'rightAnkleRot',   # 5

    'lowerBackRot',    # 6
    'upperBackRot',    # 7
    'chestRot',        # 8
    'lowerNeckRot',    # 9
    'upperNeckRot',    # 10

    'leftClavicleRot', # 11
    'leftShoulderRot', # 12
    'leftElbowRot',    # 13
    'rightClavicleRot',# 14
    'rightShoulderRot',# 15
    'rightElbowRot',   # 16

    # Velocity
    'baseLinVel',
    'baseAngVel',

    'leftHipVel',
    'leftKneeVel',
    'leftAnkleVel',
    'rightHipVel',
    'rightKneeVel',
    'rightAnkleVel',

    'lowerBackVel',
    'upperBackVel',
    'chestVel',
    'lowerNeckVel',
    'upperNeckVel',

    'leftClavicleVel',
    'leftShoulderVel',
    'leftElbowVel',
    'rightClavicleVel',
    'rightShoulderVel',
    'rightElbowVel',
])


def AxisAngle2Quaternion(angle):
    angle = np.array(angle)
    q = p.getQuaternionFromAxisAngle(angle/(np.linalg.norm(angle) + 1e-6), np.linalg.norm(angle))
    return list(q)

def Quaternion2AxisAngle(quat):
    axis, angle = p.getAxisAngleFromQuaternion(quat)
    angVel = [axis[0] * angle, axis[1] * angle, axis[2] * angle]
    return list(angVel)

def StateVector2StateList(state):
    state = [list(state.basePos), list(state.baseOrn) \
               , list(state.leftHipRot), list(state.leftKneeRot), list(state.leftAnkleRot) \
               , list(state.rightHipRot), list(state.rightKneeRot), list(state.rightAnkleRot) \
               , list(state.lowerBackRot), list(state.upperBackRot), list(state.chestRot), list(state.lowerNeckRot), list(state.upperNeckRot) \
               , list(state.leftClavicleRot), list(state.leftShoulderRot), list(state.leftElbowRot) \
               , list(state.rightClavicleRot), list(state.rightShoulderRot), list(state.rightElbowRot) \
               , list(state.baseLinVel), list(state.baseAngVel) \
               , list(state.leftHipVel), list(state.leftKneeVel), list(state.leftAnkleVel) \
               , list(state.rightHipVel), list(state.rightKneeVel), list(state.rightAnkleVel) \
               , list(state.lowerBackVel), list(state.upperBackVel), list(state.chestVel), list(state.lowerNeckVel), list(state.upperNeckVel) \
               , list(state.leftClavicleVel), list(state.leftShoulderVel), list(state.leftElbowVel) \
               , list(state.rightClavicleVel), list(state.rightShoulderVel), list(state.rightElbowVel) ]

    return state

def StateVector2AxisAngle(state_vector):
    state_list = StateVector2StateList(state_vector)
    axisangle = []
    for i, s in enumerate(state_list):
        if i > 0 and i < 19:
            s = Quaternion2AxisAngle(s)
        axisangle.append(s)
    axisangle = np.array(axisangle).reshape(-1,)
    return axisangle

def StateList2StateVector(state_list):
    State = StateVector(
        # Position
        basePos = state_list[0],
        baseOrn = state_list[1],

        leftHipRot = state_list[2],
        leftKneeRot = state_list[3],
        leftAnkleRot = state_list[4],
        rightHipRot = state_list[5],
        rightKneeRot = state_list[6],
        rightAnkleRot = state_list[7],

        lowerBackRot = state_list[8],
        upperBackRot = state_list[9],
        chestRot = state_list[10],
        lowerNeckRot = state_list[11],
        upperNeckRot = state_list[12],

        leftClavicleRot = state_list[13],
        leftShoulderRot = state_list[14],
        leftElbowRot = state_list[15],
        rightClavicleRot = state_list[16],
        rightShoulderRot = state_list[17],
        rightElbowRot = state_list[18],

        # Velocity
        baseLinVel = state_list[19],
        baseAngVel = state_list[20],

        leftHipVel = state_list[21],
        leftKneeVel = state_list[22],
        leftAnkleVel = state_list[23],
        rightHipVel = state_list[24],
        rightKneeVel = state_list[25],
        rightAnkleVel = state_list[26],

        lowerBackVel = state_list[27],
        upperBackVel = state_list[28],
        chestVel = state_list[29],
        lowerNeckVel = state_list[30],
        upperNeckVel = state_list[31],

        leftClavicleVel = state_list[32],
        leftShoulderVel = state_list[33],
        leftElbowVel = state_list[34],
        rightClavicleVel = state_list[35],
        rightShoulderVel = state_list[36],
        rightElbowVel = state_list[37],
    )
    return State

def AxisAngleTarPose2QuaternionTarPose(pose):
    # pose = [0] * 6 + pose.tolist()
    pose = np.array(pose).reshape(-1, 3)
    assert len(pose) == 19
    tar_pose = []
    for i, p in enumerate(pose):
        if i == 0: # translation
            tar_pose += list(p)
        else:
            tar_pose += AxisAngle2Quaternion(p)

    return tar_pose

def AxisAnglePose2StateVector(pose):
    pose = np.array(pose).reshape(-1, 3)
    assert len(pose) == 19
    state_list = []
    for i, p in enumerate(pose):
        if i == 0: # translation
            state_list.append(list(p))
        else:
            state_list.append(AxisAngle2Quaternion(p))
    for i in range(19):
        state_list.append([0,0,0])
    state_vector = StateList2StateVector(state_list)
    return state_vector

def AxisAngleState2StateVector(state):
    state = np.array(state).reshape(-1, 3)
    assert len(state) == 38
    state_list = []
    for i, p in enumerate(state):
        if i > 0 and i < 19: # translation
            state_list.append(AxisAngle2Quaternion(p))
        else:
            state_list.append(list(p))
    state_vector = StateList2StateVector(state_list)
    return state_vector
