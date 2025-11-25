import cv2
import mediapipe as mp
import mediapipe.python.solutions.pose as m_pose
import numpy as np
import numpy.typing as npt
import math
import csv
import os
import argparse
import filters
import statistics
from typing import Any, Final, Iterator, Union
from dataclasses import dataclass
import yaml
from yaml import load
import platform
from pathlib import Path
import json

@dataclass
class Coordinates:
    x: float
    y: float
    z: float = 0.0

min_time_delta = 0.08   # Minimum time between data points

def alphapose(gesture, video, conf, write=None):
    # for gesture, video in zip(gestures, videos):
    if not os.path.isfile(gesture):
        print(f"{gesture} was not found, skipping...")
        return

    # Filters class
    fil = filters.Filters(motion_name=gesture, joint_information=conf["joint_information"], motion_settings=conf["motion_settings"])
    
    curr_time=0
    webcam_cap = 0
    
    writeAnalysis = True
    writeScatter = True

    cap = cv2.VideoCapture(video)
    


    # else:
    #     cap = cv2.VideoCapture(0) # 0 for web camera input
    no_video = False
    

    # STATIC VARS
    init_step = True                # Boolean tracks if frame is the initial frame for base joint coordinates
    cap_fail = False                # Boolean set true if essential joints aren't initially present

    # Keypoint lists
    kp_list =   [
                    'HEAD', 'LEFT_EYE', 'RIGHT_EYE', 'LEFT_EAR', 'RIGHT_EAR',
                    'LEFT_SHOULDER', 'RIGHT_SHOULDER', 'LEFT_ELBOW', 'RIGHT_ELBOW',
                    'LEFT_WRIST', 'RIGHT_WRIST', 'LEFT_HIP', 'RIGHT_HIP',
                    'LEFT_KNEE', 'RIGHT_KNEE', 'LEFT_ANKLE', 'RIGHT_ANKLE',
                    'NOSE', 'NECK', 'HIP', 
                    'LEFT_TOE', 'RIGHT_TOE', 'LEFT_FOOT', 'RIGHT_FOOT', 'LEFT_HEEL', 'RIGHT_HEEL',
                ]
    # # REAL Keypoint lists
    # kp_list =   [
    #                 'NOSE', 'LEFT_EYE', 'RIGHT_EYE', 'LEFT_EAR', 'RIGHT_EAR',
    #                 'LEFT_SHOULDER', 'RIGHT_SHOULDER', 'LEFT_ELBOW', 'RIGHT_ELBOW',
    #                 'LEFT_WRIST', 'RIGHT_WRIST', 'LEFT_HIP', 'RIGHT_HIP',
    #                 'LEFT_KNEE', 'RIGHT_KNEE', 'LEFT_ANKLE', 'RIGHT_ANKLE',
    #                 'HEAD', 'NECK', 'HIP', 
    #                 'LEFT_TOE', 'RIGHT_TOE', 'LEFT_FOOT', 'RIGHT_FOOT', 'LEFT_HEEL', 'RIGHT_HEEL',
    #             ]
    # kp_links =  [

    # ]

    AngleHuman = []
    Time = []
    # Angle names for exporting to CSV
    filteredAngles = [['Time', 'LShoulderRoll', 'LElbowRoll', 'RShoulderRoll', 'RElbowRoll', 'HeadYaw', 'HeadPitch', 'LShoulderPitch', 'RShoulderPitch', 'LElbowYaw', 'RElbowYaw', 'HipRoll', 'HipPitch', 'LHipRoll', 'RHipRoll', 'LHipPitch', 'RHipPitch', 'LKneePitch', 'RKneePitch', 'LWristYaw', 'RWristYaw', 'LHand', 'RHand']]

    # list_range = range(0, 22, 1)
    list_range = range(len(filteredAngles[0][1:]))
    sample = [[] for _ in list_range]

    # Angle names for exporting to CSV
    filteredAngles = [['Time', 'LShoulderRoll', 'LElbowRoll', 'RShoulderRoll', 'RElbowRoll', 'HeadYaw', 'HeadPitch', 'LShoulderPitch', 'RShoulderPitch', 'LElbowYaw', 'RElbowYaw', 'HipRoll', 'HipPitch', 'LHipRoll', 'RHipRoll', 'LHipPitch', 'RHipPitch', 'LKneePitch', 'RKneePitch', 'LWristYaw', 'RWristYaw', 'LHand', 'RHand']]
    
    out_3d_labels = [[['LeftShoulder']], [['RightShoulder']], [['LeftElbow']], [['RightElbow']], [['LeftWrist']], [['RightWrist']], [['LeftHip']], [['RightHip']], [['LeftKnee']], [['RightKnee']], [['LeftAnkle']], [['RightAnkle']]]
    out_3d = []
    add_time = 0
    prev_time = 0

    with open(gesture, 'r') as f:
        alphapose = json.load(f)

    coordinates = {}
    id = "-1.jpg"
    for step in alphapose:
        # Ignore keypoints from multiple people captured in frame
        if id == step["image_id"]:
            continue
        id = step["image_id"]


        s, frame = cap.read()
        cv2.imshow("AlphaPose", frame)
        cv2.waitKey(int(cap.get(cv2.CAP_PROP_FPS)))


        i = 0
        kp_iterator = iter(kp_list[0])
        name_iterator = iter(kp_list[1])
        kp = {}
        xy = {}
        for names in range(len(kp_list)):
            try:
                kp[kp_list[names]] = Coordinates(x=np.float64(step["keypoints"][i]), y=np.float64(step["keypoints"][i+1]))
                xy[kp_list[names]] = np.column_stack([step["keypoints"][i], step["keypoints"][i+1]])
                i = i + 3
                cap_fail = False

            except AttributeError:
                cap_fail = True

        # If any essentail keypoints have failed to be identified, try again
        if cap_fail == True:
            cap_fail = False
        else:

            # Calculate each body segment vector in 2D
            LS_LE = xy["LEFT_ELBOW"] - xy["LEFT_SHOULDER"]      # Left Shoulder to Left Elbow
            LE_LS = xy["LEFT_SHOULDER"] - xy["LEFT_ELBOW"]      # Left Elbow to Left Shoulder
            LW_LE = xy["LEFT_ELBOW"] - xy["LEFT_WRIST"]         # Left Wrist to Left Elbow
            LS_LH = xy["LEFT_HIP"] - xy["LEFT_SHOULDER"]        # Left Shoulder to Left Hip

            RS_RE = xy["RIGHT_ELBOW"] - xy["RIGHT_SHOULDER"]    # Right Shoulder to Right Elbow
            RE_RS = xy["RIGHT_SHOULDER"] - xy["RIGHT_ELBOW"]    # Right Elbow to Right Shoulder
            RW_RE = xy["RIGHT_ELBOW"] - xy["RIGHT_WRIST"]       # Right Wrist to Right Elbow
            RS_RH = xy["RIGHT_HIP"] - xy["RIGHT_SHOULDER"]      # Right Shoulder to Right Hip

            RS_LS = xy["LEFT_SHOULDER"] - xy["RIGHT_SHOULDER"]  # Right Shoulder to Left Shoulder

            LK_LH = xy["LEFT_HIP"] - xy["LEFT_KNEE"]            # Left Knee to Left Hip
            LH_LK = xy["LEFT_KNEE"] - xy["LEFT_HIP"]            # Left Hip to Left Knee
            LA_LK = xy["LEFT_KNEE"] - xy["LEFT_FOOT"]          # Left Ankle to Left Knee
            LK_LA = xy["LEFT_FOOT"] - xy["LEFT_KNEE"]          # Left Knee to Left Ankle

            RK_RH = xy["RIGHT_HIP"] - xy["RIGHT_KNEE"]          # Right Knee to Right Hip
            RH_RK = xy["RIGHT_KNEE"] - xy["RIGHT_HIP"]          # Right Hip to Right Knee
            RA_RK = xy["RIGHT_KNEE"] - xy["RIGHT_FOOT"]        # Right Ankle to Right Knee
            RK_RA = xy["RIGHT_FOOT"] - xy["RIGHT_KNEE"]        # Right Knee to Right Ankle

            RK_LK = xy["LEFT_KNEE"] - xy["RIGHT_KNEE"]          # Left Knee to Right Knee        
            
            if init_step is True:
                l1_left = np.linalg.norm(LE_LS[:])  # Upper left arm
                l2_left = np.linalg.norm(LW_LE[:])  # Lower left arm
                l3_left = np.linalg.norm(LS_LH[:])  # Left torso
                l4_left = np.linalg.norm(LK_LH[:])  # Upper left leg
                l5_left = np.linalg.norm(LA_LK[:])  # Lower left leg

                l1_right = np.linalg.norm(RE_RS[:])  # Upper right arm
                l2_right = np.linalg.norm(RW_RE[:])  # Lower right arm
                l3_right = np.linalg.norm(RS_RH[:])  # Right torso
                l4_right = np.linalg.norm(RK_RH[:])  # Upper Right leg
                l5_right = np.linalg.norm(RA_RK[:])  # Lower Right leg

                shoulders = np.linalg.norm(RS_LS[:])                    # Shouler original width
                torso = kp["RIGHT_HIP"].y - kp["RIGHT_SHOULDER"].y      # Torso original height
                hpa = kp["HEAD"].y - RS_LS[0][1]                        # Head original angle

            # Calculate depth between left shoulder and left elbow
            dz = (l1_left ** 2) - (((kp["LEFT_SHOULDER"].x - kp["LEFT_ELBOW"].x) ** 2) + ((kp["LEFT_SHOULDER"].y - kp["LEFT_ELBOW"].y) ** 2))
            if dz <= 0.0:
                dz = 0.0
            kp["LEFT_ELBOW"].z = math.sqrt(dz)
                

            # Calculate depth between right shoulder and right elbow
            dz = (l1_right ** 2) - (((kp["RIGHT_SHOULDER"].x - kp["RIGHT_ELBOW"].x) ** 2) + ((kp["RIGHT_SHOULDER"].y - kp["RIGHT_ELBOW"].y) ** 2))
            if dz <= 0.0:
                dz = 0.0
            kp["RIGHT_ELBOW"].z = math.sqrt(dz)

            # Calculate depth between left elbow and left wrist
            dz = (l2_left ** 2) - (((kp["LEFT_ELBOW"].x - kp["LEFT_WRIST"].x) ** 2) + ((kp["LEFT_ELBOW"].y - kp["LEFT_WRIST"].y) ** 2))
            if dz <= 0.0:
                dz = 0.0
            kp["LEFT_WRIST"].z = math.sqrt(dz) + kp["LEFT_ELBOW"].z

            # Calculate depth between right elbow and right wrist
            dz = (l2_right ** 2) - (((kp["RIGHT_ELBOW"].x - kp["RIGHT_WRIST"].x) ** 2) + ((kp["RIGHT_ELBOW"].y - kp["RIGHT_WRIST"].y) ** 2))
            if dz <= 0.0:
                dz = 0.0
            kp["RIGHT_WRIST"].z = math.sqrt(dz) + kp["RIGHT_ELBOW"].z
            
            # Calculate depth between left hip and left shoulder
            dz = (l3_left ** 2) - (((kp["LEFT_SHOULDER"].x - kp["LEFT_HIP"].x) ** 2) + ((kp["LEFT_SHOULDER"].y - kp["LEFT_HIP"].y) ** 2))
            if dz <= 0.0:
                dz = 0.0
            kp["LEFT_SHOULDER"].z = math.sqrt(dz)
            
            # Calculate depth between right hip and right shoulder
            dz = (l3_right ** 2) - (((kp["RIGHT_SHOULDER"].x - kp["RIGHT_HIP"].x) ** 2) + ((kp["RIGHT_SHOULDER"].y - kp["RIGHT_HIP"].y) ** 2))
            if dz <= 0.0:
                dz = 0.0
            kp["RIGHT_SHOULDER"].z = math.sqrt(dz)

            # Calculate depth between right knee and right hip
            dz = (l4_left ** 2) - (((kp["LEFT_HIP"].x - kp["LEFT_KNEE"].x) ** 2) + ((kp["LEFT_HIP"].y - kp["LEFT_KNEE"].y) ** 2))
            if dz <= 0.0:
                dz = 0.0
            kp["LEFT_HIP"].z = math.sqrt(dz)

            # Calculate depth between right knee and right hip
            dz = (l4_right ** 2) - (((kp["RIGHT_HIP"].x - kp["RIGHT_KNEE"].x) ** 2) + ((kp["RIGHT_HIP"].y - kp["RIGHT_KNEE"].y) ** 2))
            if dz <= 0.0:
                dz = 0.0
            kp["RIGHT_HIP"].z = math.sqrt(dz)

            # Calculate depth between right ankle and right knee
            dz = (l5_left ** 2) - (((kp["LEFT_KNEE"].x - kp["LEFT_ANKLE"].x) ** 2) + ((kp["LEFT_KNEE"].y - kp["LEFT_ANKLE"].y) ** 2))
            if dz <= 0.0:
                dz = 0.0
            kp["LEFT_KNEE"].z = math.sqrt(dz)

            # Calculate depth between right ankle and right knee
            dz = (l5_right ** 2) - (((kp["RIGHT_KNEE"].x - kp["RIGHT_ANKLE"].x) ** 2) + ((kp["RIGHT_KNEE"].y - kp["RIGHT_ANKLE"].y) ** 2))
            if dz <= 0.0:
                dz = 0.0
            kp["RIGHT_KNEE"].z = math.sqrt(dz)

            # Save 3D angles for graphs [Shoulder & Hip coordinates are anchored in the Z axis]
            out_3d.append([ [kp["LEFT_SHOULDER"].x, kp["RIGHT_SHOULDER"].x, kp["LEFT_ELBOW"].x, kp["RIGHT_ELBOW"].x, kp["LEFT_WRIST"].x, kp["RIGHT_WRIST"].x, kp["LEFT_HIP"].x, kp["RIGHT_HIP"].x, kp["LEFT_KNEE"].x, kp["RIGHT_KNEE"].x, kp["LEFT_FOOT"].x, kp["RIGHT_FOOT"].x], 
                            [kp["LEFT_SHOULDER"].y, kp["RIGHT_SHOULDER"].y, kp["LEFT_ELBOW"].y, kp["RIGHT_ELBOW"].y, kp["LEFT_WRIST"].y, kp["RIGHT_WRIST"].y, kp["LEFT_HIP"].y, kp["RIGHT_HIP"].y, kp["LEFT_KNEE"].y, kp["RIGHT_KNEE"].y, kp["LEFT_FOOT"].y, kp["RIGHT_FOOT"].y], 
                            [kp["LEFT_SHOULDER"].z, kp["RIGHT_SHOULDER"].z, kp["LEFT_ELBOW"].z, kp["RIGHT_ELBOW"].z, kp["LEFT_WRIST"].z, kp["RIGHT_WRIST"].z, kp["LEFT_HIP"].z, kp["RIGHT_HIP"].z, kp["LEFT_KNEE"].z, kp["RIGHT_KNEE"].z, kp["LEFT_FOOT"].z, kp["RIGHT_FOOT"].z]
                        ])

            # Calculate the hip roll angles
            # Current horizontal distance between the 2 shoulders over the distance between them
            adj = (kp["LEFT_SHOULDER"].x - kp["RIGHT_SHOULDER"].x) / np.linalg.norm(RS_LS[:])
            if adj >= 1:                                        # Keeping the ratio less than or equal to 1
                adj = 1
            phi = np.arccos(adj)                                # Arc cos to get the angle
            if kp["RIGHT_SHOULDER"].y < kp["LEFT_SHOULDER"].y:  # If right shoulder is above the left shoulder then the direction of hip roll is reversed.
                phi = phi * -1
            HipRoll = -(phi)

            # Calculate the hip pitch angles
            adj = (kp["RIGHT_HIP"].y - kp["RIGHT_SHOULDER"].y) / torso      # Current height of torso over the original height
            if adj >= 1:                                                    # Keeping the ratio less than or equal to 1
                adj = 1
            phi = np.arccos(adj)                                            # Hip pitch angle for leaning forward is negative
            if np.linalg.norm(RS_LS[:]) - shoulders > 0:                    # If the shoulders are closer to the camera, it indicates a lean forward
                phi = phi * (-1.0)
            HipPitch = phi

            # Calculate the head yaw angles
            d = np.linalg.norm(RS_LS[:]) / 2                                                                                    # Half of initial distance between right and left shoulder

            if (kp["HEAD"].x - kp["RIGHT_SHOULDER"].x) / d >= 0.9 and (kp["HEAD"].x - kp["RIGHT_SHOULDER"].x) / d <= 1.1:       # Estimating the angle to be 0° if the nose
                hy = 0.0                                                                                                        # X coordinate doesn't exceed 10% from each side

            elif (kp["HEAD"].x - kp["RIGHT_SHOULDER"].x) / d < 0.9:                                                             # Angle of looking to the right based on how much
                hy = ((d - (kp["HEAD"].x - kp["RIGHT_SHOULDER"].x)) / d) * -(np.pi / 2)                                         # the nose is approaching the right shoulder.
                if hy <= -np.pi / 2:                                                                                            # Maximum head yaw angle to the right is -90°.
                    hy = -np.pi / 2

            elif (kp["HEAD"].x - kp["RIGHT_SHOULDER"].x) / d > 1.1:                                                             # Angle of looking to the right based on how much
                hy = (((kp["HEAD"].x - kp["RIGHT_SHOULDER"].x) - d) / d) * (np.pi / 2)                                          # the nose is approaching the left shoulder.
                if hy >= np.pi / 2:                                                                                             # Maximum head yaw angle to the left is 90°.
                    hy = np.pi / 2
            HeadYaw = ((hy + 0.067) - (HipRoll * 2.8))                                                                          # Offset by 0.067 appears to make head yaw more accurate

            # Calculate the head pitch angles
            if (hpa / (kp["HEAD"].y - RS_LS[0][1]) >= 0.95) and (hpa / (kp["HEAD"].y - RS_LS[0][1]) <= 1.05):
                hp = 0.0

            elif (hpa / (kp["HEAD"].y - RS_LS[0][1]) < 0.95):
                hp = (((hpa - (kp["HEAD"].y - RS_LS[0][1])) / hpa) * -np.pi/2) - 0.067
                if hp < -np.pi / 6:
                    hp = -np.pi / 6

            elif (hpa / (kp["HEAD"].y - RS_LS[0][1]) > 1.05):
                hp = ((((kp["HEAD"].y - RS_LS[0][1]) - hpa) / hpa) * np.pi/2) - 0.067
                if hp > np.pi / 6:
                    hp = np.pi / 6
            HeadPitch = hp

            # 3D coordinates
            xyz = {'LEFT_SHOULDER': np.column_stack([kp["LEFT_SHOULDER"].x, kp["LEFT_SHOULDER"].y, 0]),
                'RIGHT_SHOULDER': np.column_stack([kp["RIGHT_SHOULDER"].x, kp["RIGHT_SHOULDER"].y, 0]),
                'LEFT_ELBOW': np.column_stack([kp["LEFT_ELBOW"].x, kp["LEFT_ELBOW"].y, kp["LEFT_ELBOW"].z]), 'RIGHT_ELBOW': np.column_stack([kp["RIGHT_ELBOW"].x, kp["RIGHT_ELBOW"].y, kp["RIGHT_ELBOW"].z]),
                'LEFT_WRIST': np.column_stack([kp["LEFT_WRIST"].x, kp["LEFT_WRIST"].y, kp["LEFT_WRIST"].z]), 'RIGHT_WRIST': np.column_stack([kp["RIGHT_WRIST"].x, kp["RIGHT_WRIST"].y, kp["RIGHT_WRIST"].z]),
                'LEFT_HIP': np.column_stack([kp["LEFT_HIP"].x, kp["LEFT_HIP"].y, kp["LEFT_HIP"].z]), 'RIGHT_HIP': np.column_stack([kp["RIGHT_HIP"].x, kp["RIGHT_HIP"].y, kp["RIGHT_HIP"].z]),
                'LEFT_KNEE': np.column_stack([kp["LEFT_KNEE"].x, kp["LEFT_KNEE"].y, kp["LEFT_KNEE"].z]), "RIGHT_KNEE": np.column_stack([kp["RIGHT_KNEE"].x, kp["RIGHT_KNEE"].y, kp["RIGHT_KNEE"].z]),
                'LEFT_FOOT': np.column_stack([kp["LEFT_FOOT"].x, kp["LEFT_FOOT"].y, 0]), "RIGHT_FOOT": np.column_stack([kp["RIGHT_FOOT"].x, kp["RIGHT_FOOT"].y, 0]),
                }

            # 3D vectors
            LS_LE_3D = xyz["LEFT_ELBOW"] - xyz["LEFT_SHOULDER"]
            RS_RE_3D = xyz["RIGHT_ELBOW"] - xyz["RIGHT_SHOULDER"]
            LE_LS_3D = xyz["LEFT_SHOULDER"] - xyz["LEFT_ELBOW"]
            LW_LE_3D = xyz["LEFT_ELBOW"] - xyz["LEFT_WRIST"]
            RE_RS_3D = xyz["RIGHT_SHOULDER"] - xyz["RIGHT_ELBOW"]
            RW_RE_3D = xyz["RIGHT_ELBOW"] - xyz["RIGHT_WRIST"]
            LH_LK_3D = xyz["LEFT_KNEE"] - xyz["LEFT_HIP"]
            LK_LA_3D = xyz["LEFT_FOOT"] - xyz["LEFT_KNEE"]
            RH_RK_3D = xyz["RIGHT_KNEE"] - xyz["RIGHT_HIP"]
            RK_RA_3D = xyz["RIGHT_FOOT"] - xyz["RIGHT_KNEE"]

            ZeroXLeft = xyz["LEFT_ELBOW"] - xyz["LEFT_SHOULDER"]
            ZeroXLeft[0, 0] = 0
            ZeroXRight = xyz["RIGHT_ELBOW"] - xyz["RIGHT_SHOULDER"]
            ZeroXRight[0, 0] = 0

            ZeroXLeftLeg = xyz["LEFT_KNEE"] - xyz["LEFT_HIP"]
            ZeroXLeftLeg[0, 0] = 0
            ZeroXRightLeg = xyz["RIGHT_KNEE"] - xyz["RIGHT_HIP"]
            ZeroXRightLeg[0, 0] = 0

            UpperArmLeft = xyz["LEFT_ELBOW"] - xyz["LEFT_SHOULDER"]
            UpperArmLeft[0, 1] = 0
            UpperArmRight = xyz["RIGHT_ELBOW"] - xyz["RIGHT_SHOULDER"]
            UpperArmRight[0, 1] = 0

            UpperLegLeft = xyz["LEFT_KNEE"] - xyz["LEFT_HIP"]
            UpperLegLeft[0, 1] = 0
            UpperLegRight = xyz["RIGHT_KNEE"] - xyz["RIGHT_HIP"]
            UpperLegRight[0, 1] = 0

            LowerLegLeft = xyz["LEFT_FOOT"] - xyz["LEFT_KNEE"]
            LowerLegLeft[0, 1] = 0
            LowerLegRight = xyz["RIGHT_FOOT"] - xyz["RIGHT_KNEE"]
            LowerLegRight[0, 1] = 0

            if init_step is True:
                LS_LE_3D_init = LS_LE_3D
                RS_RE_3D_init = RS_RE_3D
                ZeroXLeft_init = ZeroXLeft
                ZeroXRight_init = ZeroXRight

            # print(kp)
            # print()

            LShoulderRoll = np.arccos((np.dot(LS_LE_3D[0, :], ZeroXLeft[0, :])) / (np.linalg.norm(LS_LE_3D[0, :]) * np.linalg.norm(ZeroXLeft[0, :])))
            RShoulderRoll = -1 * np.arccos((np.dot(RS_RE_3D[0, :], ZeroXRight[0, :])) / (np.linalg.norm(RS_RE_3D[0, :]) * np.linalg.norm(ZeroXRight[0, :])))
            LElbowRoll = -1 * np.arccos((np.dot(LE_LS_3D[0, :], LW_LE_3D[0, :])) / (np.linalg.norm(LE_LS_3D[0, :]) * np.linalg.norm(LW_LE_3D[0, :])))
            RElbowRoll = np.arccos((np.dot(RE_RS_3D[0, :], RW_RE_3D[0, :])) / (np.linalg.norm(RE_RS_3D[0, :]) * np.linalg.norm(RW_RE_3D[0, :])))

            LShoulderPitch = np.arccos((np.dot(UpperArmLeft[0, :], LS_LE_3D[0, :])) / (np.linalg.norm(UpperArmLeft[0, :]) * np.linalg.norm(LS_LE_3D[0, :])))
            if kp["LEFT_SHOULDER"].y > kp["LEFT_ELBOW"].y:
                LShoulderPitch = LShoulderPitch * -1

            RShoulderPitch = np.arccos((np.dot(UpperArmRight[0, :], RS_RE_3D[0, :])) / (np.linalg.norm(UpperArmRight[0, :]) * np.linalg.norm(RS_RE_3D[0, :])))
            if kp["RIGHT_SHOULDER"].y > kp["RIGHT_ELBOW"].y:
                RShoulderPitch = RShoulderPitch * -1
            
            if kp["LEFT_ELBOW"].y - kp["LEFT_WRIST"].y > 0.2 * l2_left:
                ley = -np.pi / 2
            elif kp["LEFT_ELBOW"].y - kp["LEFT_WRIST"].y < 0 and -(kp["LEFT_ELBOW"].y - kp["LEFT_WRIST"].y) > 0.2 * l2_left and LShoulderRoll > 0.7:
                ley = np.pi / 2
            else:
                ley = 0.0
            LElbowYaw = ley

            if kp["RIGHT_ELBOW"].y - kp["RIGHT_WRIST"].y > 0.2 * l2_right:
                rey = np.pi / 2
            elif kp["RIGHT_ELBOW"].y - kp["RIGHT_WRIST"].y < 0 and -(kp["RIGHT_ELBOW"].y - kp["RIGHT_WRIST"].y) > 0.2 * l2_right and RShoulderRoll < -0.7:
                rey = -np.pi / 2
            else:
                rey = 0.0
            RElbowYaw = rey

            # Prevent shoulders from moving when hips move 
            if (HipRoll > 0):
                RShoulderRoll = (RShoulderRoll + HipRoll)
            else:
                LShoulderRoll = (LShoulderRoll + HipRoll)
            RShoulderPitch = (RShoulderPitch - HipPitch)
            LShoulderPitch = (LShoulderPitch - HipPitch)

            # LHipRoll = HipRoll + np.arccos((np.dot(LH_LK_3D[0, :], ZeroXLeftLeg[0, :])) / (np.linalg.norm(LH_LK_3D[0, :]) * np.linalg.norm(ZeroXLeftLeg[0, :])))
            # RHipRoll = HipRoll + np.arccos((np.dot(RH_RK_3D[0, :], ZeroXRightLeg[0, :])) / (np.linalg.norm(RH_RK_3D[0, :]) * np.linalg.norm(ZeroXRightLeg[0, :])))
            # LHipPitch = HipPitch + np.arcsin((np.dot(UpperLegLeft[0, :], LH_LK_3D[0, :])) / (np.linalg.norm(UpperLegLeft[0, :]) * np.linalg.norm(LH_LK_3D[0, :])))
            # RHipPitch = HipPitch + np.arcsin((np.dot(UpperLegRight[0, :], RH_RK_3D[0, :])) / (np.linalg.norm(UpperLegRight[0, :]) * np.linalg.norm(RH_RK_3D[0, :])))

            # LKneePitch = np.arcsin((np.dot(LK_LA_3D[0, :], LowerLegLeft[0, :])) / (np.linalg.norm(LK_LA_3D[0, :]) * np.linalg.norm(LowerLegLeft[0, :])))
            # RKneePitch = np.arcsin((np.dot(RK_RA_3D[0, :], LowerLegRight[0, :])) / (np.linalg.norm(RK_RA_3D[0, :]) * np.linalg.norm(LowerLegRight[0, :])))
            
            curr_time = cap.get(cv2.CAP_PROP_POS_MSEC)/1000 + 1/cap.get(cv2.CAP_PROP_FPS)
            # curr_time = curr_time + 0.02
            # angles = [LShoulderRoll, LElbowRoll, RShoulderRoll, RElbowRoll, HeadYaw, HeadPitch, LShoulderPitch, RShoulderPitch, LElbowYaw, RElbowYaw, HipRoll, HipPitch, LHipRoll, RHipRoll, LHipPitch, RHipPitch, LKneePitch, RKneePitch]
            angles = [LShoulderRoll, LElbowRoll, RShoulderRoll, RElbowRoll, HeadYaw, HeadPitch, LShoulderPitch, RShoulderPitch, LElbowYaw, RElbowYaw, HipRoll, HipPitch, 0, 0, 0, 0, 0, 0, 0.5, 0.5, 0.5, 0.5]
            for i in range(len(angles)):
                # print(f"{angles[i]}: {type(angles[i])}")
                if np.isnan(angles[i]):
                    angles[i] = 0.0
            for i, a in zip(list_range, angles):
                sample[i].append(a)

            if curr_time - add_time >= min_time_delta:  
                add_time = curr_time
                temp = []
                for arr in sample:
                    temp.append(statistics.mean(arr))
                    arr.clear()
                    
                AngleHuman.append(temp)
                Time.append(curr_time)

            if (curr_time == prev_time):
                curr_time = curr_time + 1/cap.get(cv2.CAP_PROP_FPS)
            prev_time = (curr_time)
            
            if init_step is True:
                init_step = False
                

    if no_video is False:
        AngleHumanRaw           = np.array(AngleHuman).T
        AngleHumanK3T05G15      = np.array(AngleHuman).T
        AngleHumanK3T10G15      = np.array(AngleHuman).T
        AngleHumanK3T15G15      = np.array(AngleHuman).T
        AngleHumanK3T10G05      = np.array(AngleHuman).T
        AngleHumanK3T10G10      = np.array(AngleHuman).T
        AngleHuman123           = np.array(AngleHuman).T
        AngleHuman1312          = np.array(AngleHuman).T
        AngleHuman1518          = np.array(AngleHuman).T
        AngleHumanK3T05G151518  = np.array(AngleHuman).T
        AngleHumanK3T15G151518  = np.array(AngleHuman).T
        AngleHumanK3T15G101518  = np.array(AngleHuman).T

        for j in range(len(AngleHumanK3T05G15)):
            AngleHumanK3T05G15[j]       = fil.blf(AngleHumanK3T05G15[j], k=3, sigma_g=0.5, sigma_t=1.5)
            AngleHumanK3T10G15[j]       = fil.blf(AngleHumanK3T10G15[j], k=3, sigma_g=1.0, sigma_t=1.5)
            AngleHumanK3T15G15[j]       = fil.blf(AngleHumanK3T15G15[j], k=3, sigma_g=1.5, sigma_t=1.5)
            AngleHumanK3T10G05[j]       = fil.blf(AngleHumanK3T10G05[j], k=3, sigma_g=1.0, sigma_t=0.5)
            AngleHumanK3T10G10[j]       = fil.blf(AngleHumanK3T10G10[j], k=3, sigma_g=1.0, sigma_t=1.0)
            AngleHuman123[j]            = fil.wma(AngleHuman123[j], weights=[1, 2, 3])
            AngleHuman1312[j]           = fil.wma(AngleHuman1312[j], weights=[1, 3, 12])
            AngleHuman1518[j]           = fil.wma(AngleHuman1518[j], weights=[1, 5, 18])
            AngleHumanK3T05G151518[j]   = fil.wma(fil.blf(AngleHumanK3T05G151518[j], k=3, sigma_g=0.5, sigma_t=1.5), weights=[1, 5, 18])
            AngleHumanK3T15G151518[j]   = fil.wma(fil.blf(AngleHumanK3T15G151518[j], k=3, sigma_g=1.5, sigma_t=1.5), weights=[1, 5, 18])
            AngleHumanK3T15G101518[j]   = fil.wma(fil.blf(AngleHumanK3T15G101518[j], k=3, sigma_g=1.5, sigma_t=1.0), weights=[1, 5, 18])
            
        AngleHumanRaw           = np.insert(arr=AngleHumanRaw, obj=0, values=np.array(Time), axis=0)
        AngleHumanK3T05G15      = np.insert(arr=AngleHumanK3T05G15, obj=0, values=np.array(Time), axis=0)
        AngleHumanK3T10G15      = np.insert(arr=AngleHumanK3T10G15, obj=0, values=np.array(Time), axis=0)
        AngleHumanK3T15G15      = np.insert(arr=AngleHumanK3T15G15, obj=0, values=np.array(Time), axis=0)
        AngleHumanK3T10G05      = np.insert(arr=AngleHumanK3T10G05, obj=0, values=np.array(Time), axis=0)
        AngleHumanK3T10G10      = np.insert(arr=AngleHumanK3T10G10, obj=0, values=np.array(Time), axis=0)
        AngleHuman123           = np.insert(arr=AngleHuman123, obj=0, values=np.array(Time), axis=0)
        AngleHuman1312          = np.insert(arr=AngleHuman1312, obj=0, values=np.array(Time), axis=0)
        AngleHuman1518          = np.insert(arr=AngleHuman1518, obj=0, values=np.array(Time), axis=0)
        AngleHumanK3T05G151518  = np.insert(arr=AngleHumanK3T05G151518, obj=0, values=np.array(Time), axis=0)
        AngleHumanK3T15G151518  = np.insert(arr=AngleHumanK3T15G151518, obj=0, values=np.array(Time), axis=0)
        AngleHumanK3T15G101518  = np.insert(arr=AngleHumanK3T15G101518, obj=0, values=np.array(Time), axis=0)
        
        AngleHumanRaw           = np.ndarray.tolist(AngleHumanRaw.T)
        AngleHumanK3T05G15      = np.ndarray.tolist(AngleHumanK3T05G15.T)
        AngleHumanK3T10G15      = np.ndarray.tolist(AngleHumanK3T10G15.T)
        AngleHumanK3T15G15      = np.ndarray.tolist(AngleHumanK3T15G15.T)
        AngleHumanK3T10G05      = np.ndarray.tolist(AngleHumanK3T10G05.T)
        AngleHumanK3T10G10      = np.ndarray.tolist(AngleHumanK3T10G10.T)
        AngleHuman123           = np.ndarray.tolist(AngleHuman123.T)
        AngleHuman1312          = np.ndarray.tolist(AngleHuman1312.T)
        AngleHuman1518          = np.ndarray.tolist(AngleHuman1518.T)
        AngleHumanK3T05G151518  = np.ndarray.tolist(AngleHumanK3T05G151518.T)
        AngleHumanK3T15G151518  = np.ndarray.tolist(AngleHumanK3T15G151518.T)
        AngleHumanK3T15G101518  = np.ndarray.tolist(AngleHumanK3T15G101518.T)
        
        if write is not None:
            # with open(gesture[:-5] + r"_ap.csv", 'w', newline='') as f:
            with open(write["gesture"], 'w', newline='') as f:
                    w = csv.writer(f, delimiter=',', quotechar='"', quoting=csv.QUOTE_MINIMAL)
                    w.writerow(filteredAngles[0])
                    # for i in AngleHumanRaw:
                    for i in AngleHumanK3T15G101518:
                        w.writerow(i)

            # with open(gesture[:-5] + r"_ap_analysis.csv", 'w', newline='') as f:
            with open(write["analysis"], 'w', newline='') as f:
            
                w = csv.writer(f, delimiter=',', quotechar='"', quoting=csv.QUOTE_MINIMAL)
                w.writerow('')
                for i in AngleHumanK3T05G15:
                    w.writerow(i)
                w.writerow('')
                for i in AngleHumanK3T10G15:
                    w.writerow(i)
                w.writerow('')
                for i in AngleHumanK3T15G15:
                    w.writerow(i)
                w.writerow('')
                for i in AngleHumanK3T10G05:
                    w.writerow(i)
                w.writerow('')
                for i in AngleHumanK3T10G10:
                    w.writerow(i)
                w.writerow('')
                for i in AngleHuman123:
                    w.writerow(i)
                w.writerow('')
                for i in AngleHuman1312:
                    w.writerow(i)
                w.writerow('')
                for i in AngleHuman1518:
                    w.writerow(i)
                w.writerow('')
                for i in AngleHumanK3T05G151518:
                    w.writerow(i)
                w.writerow('')
                for i in AngleHumanK3T15G151518:
                    w.writerow(i)
                w.writerow('')
                for i in AngleHumanK3T15G101518:
                    w.writerow(i)
                    
            write_3d = []
            # with open(os.path.expanduser("~") + r"/pepper-motion-mimicking/csv/scatter/" + args.name + r"_coordinates.csv", 'w', newline='') as f:
            with open(write["scatter"], 'w', newline='') as f:
                # /media/finn/Expansion/wd/pepper-motion-mimicking/videos/pose-videos/wave.mp4_analysis.csv
                w = csv.writer(f, delimiter=',', quotechar='"', quoting=csv.QUOTE_MINIMAL)
                if writeScatter is True:
                    for i in range(len(out_3d_labels)):
                        write_3d.append(out_3d_labels[i])
                        x = ['x']
                        y = ['y']
                        z = ['z']
                        for j in range(len(out_3d)):
                            x.append(out_3d[j][0][i])
                            y.append(out_3d[j][1][i])
                            z.append(out_3d[j][2][i])
                        write_3d[i].append(x)
                        write_3d[i].append(y)
                        write_3d[i].append(z)
                
                    for x in write_3d:
                        for y in x:
                            w.writerow(y)


def motionbert(gesture, video, conf, write=None):
    # for gesture, video in zip(gestures, videos):
    if not os.path.isfile(gesture):
        print(f"{gesture} was not found")
        return

    # Filters class
    fil = filters.Filters(motion_name=gesture, joint_information=conf["joint_information"], motion_settings=conf["motion_settings"])
    
    curr_time=0
    webcam_cap = 0
    
    writeAnalysis = True
    writeScatter = True


    cap = cv2.VideoCapture(video)
    no_video = False
    

    # STATIC VARS
    init_step = True                # Boolean tracks if frame is the initial frame for base joint coordinates
    cap_fail = False                # Boolean set true if essential joints aren't initially present

    # Keypoint lists
    kp_list =   [
                    "HIP",
                    "RIGHT_HIP",
                    "RIGHT_KNEE",
                    "RIGHT_FOOT",
                    "LEFT_HIP",
                    "LEFT_KNEE",
                    "LEFT_FOOT",
                    "SPINE",
                    "THORAX",
                    "NECK",
                    "HEAD",
                    "LEFT_SHOULDER",
                    "LEFT_ELBOW",
                    "LEFT_WRIST",
                    "RIGHT_SHOULDER",
                    "RIGHT_ELBOW",
                    "RIGHT_WRIST",
                ]

    AngleHuman = []
    Time = []
    # Angle names for exporting to CSV
    filteredAngles = [['Time', 'LShoulderRoll', 'LElbowRoll', 'RShoulderRoll', 'RElbowRoll', 'HeadYaw', 'HeadPitch', 'LShoulderPitch', 'RShoulderPitch', 'LElbowYaw', 'RElbowYaw', 'HipRoll', 'HipPitch', 'LHipRoll', 'RHipRoll', 'LHipPitch', 'RHipPitch', 'LKneePitch', 'RKneePitch', 'LWristYaw', 'RWristYaw', 'LHand', 'RHand']]

    # list_range = range(0, 22, 1)
    list_range = range(len(filteredAngles[0][1:]))
    sample = [[] for _ in list_range]

    # Angle names for exporting to CSV
    filteredAngles = [['Time', 'LShoulderRoll', 'LElbowRoll', 'RShoulderRoll', 'RElbowRoll', 'HeadYaw', 'HeadPitch', 'LShoulderPitch', 'RShoulderPitch', 'LElbowYaw', 'RElbowYaw', 'HipRoll', 'HipPitch', 'LHipRoll', 'RHipRoll', 'LHipPitch', 'RHipPitch', 'LKneePitch', 'RKneePitch', 'LWristYaw', 'RWristYaw', 'LHand', 'RHand']]
    
    out_3d_labels = [[['LeftShoulder']], [['RightShoulder']], [['LeftElbow']], [['RightElbow']], [['LeftWrist']], [['RightWrist']], [['LeftHip']], [['RightHip']], [['LeftKnee']], [['RightKnee']], [['LeftAnkle']], [['RightAnkle']]]
    out_3d = []
    add_time = 0
    prev_time = 0

    motionbert = np.load(gesture)
    
    for step in motionbert:
        s, frame = cap.read()
        cv2.imshow("AlphaPose", frame)
        cv2.waitKey(int(cap.get(cv2.CAP_PROP_FPS)))

        kp_iterator = iter(kp_list[0])
        name_iterator = iter(kp_list[1])
        kp = {}
        xy = {}
        for names in range(len(kp_list)):
            try:
                kp[kp_list[names]] = Coordinates(x=np.float64(step[names][0]), y=np.float64(step[names][1]), z=np.float64(step[names][2]))
                xy[kp_list[names]] = np.column_stack([step[names][0], step[names][1], step[names][2]])
                cap_fail = False

            except AttributeError:
                cap_fail = True

        # If any essentail keypoints have failed to be identified, try again
        if cap_fail == True:
            cap_fail = False
        else:

            # Calculate each body segment vector in 2D
            LS_LE = xy["LEFT_ELBOW"] - xy["LEFT_SHOULDER"]      # Left Shoulder to Left Elbow
            LE_LS = xy["LEFT_SHOULDER"] - xy["LEFT_ELBOW"]      # Left Elbow to Left Shoulder
            LW_LE = xy["LEFT_ELBOW"] - xy["LEFT_WRIST"]         # Left Wrist to Left Elbow
            LS_LH = xy["LEFT_HIP"] - xy["LEFT_SHOULDER"]        # Left Shoulder to Left Hip

            RS_RE = xy["RIGHT_ELBOW"] - xy["RIGHT_SHOULDER"]    # Right Shoulder to Right Elbow
            RE_RS = xy["RIGHT_SHOULDER"] - xy["RIGHT_ELBOW"]    # Right Elbow to Right Shoulder
            RW_RE = xy["RIGHT_ELBOW"] - xy["RIGHT_WRIST"]       # Right Wrist to Right Elbow
            RS_RH = xy["RIGHT_HIP"] - xy["RIGHT_SHOULDER"]      # Right Shoulder to Right Hip

            RS_LS = xy["LEFT_SHOULDER"] - xy["RIGHT_SHOULDER"]  # Right Shoulder to Left Shoulder

            LK_LH = xy["LEFT_HIP"] - xy["LEFT_KNEE"]            # Left Knee to Left Hip
            LH_LK = xy["LEFT_KNEE"] - xy["LEFT_HIP"]            # Left Hip to Left Knee
            LA_LK = xy["LEFT_KNEE"] - xy["LEFT_FOOT"]          # Left Ankle to Left Knee
            LK_LA = xy["LEFT_FOOT"] - xy["LEFT_KNEE"]          # Left Knee to Left Ankle

            RK_RH = xy["RIGHT_HIP"] - xy["RIGHT_KNEE"]          # Right Knee to Right Hip
            RH_RK = xy["RIGHT_KNEE"] - xy["RIGHT_HIP"]          # Right Hip to Right Knee
            RA_RK = xy["RIGHT_KNEE"] - xy["RIGHT_FOOT"]        # Right Ankle to Right Knee
            RK_RA = xy["RIGHT_FOOT"] - xy["RIGHT_KNEE"]        # Right Knee to Right Ankle

            RK_LK = xy["LEFT_KNEE"] - xy["RIGHT_KNEE"]          # Left Knee to Right Knee        
            
            if init_step is True:
                l1_left = np.linalg.norm(LE_LS[:])  # Upper left arm
                l2_left = np.linalg.norm(LW_LE[:])  # Lower left arm
                l3_left = np.linalg.norm(LS_LH[:])  # Left torso
                l4_left = np.linalg.norm(LK_LH[:])  # Upper left leg
                l5_left = np.linalg.norm(LA_LK[:])  # Lower left leg

                l1_right = np.linalg.norm(RE_RS[:])  # Upper right arm
                l2_right = np.linalg.norm(RW_RE[:])  # Lower right arm
                l3_right = np.linalg.norm(RS_RH[:])  # Right torso
                l4_right = np.linalg.norm(RK_RH[:])  # Upper Right leg
                l5_right = np.linalg.norm(RA_RK[:])  # Lower Right leg

                shoulders = np.linalg.norm(RS_LS[:])                    # Shouler original width
                torso = kp["RIGHT_HIP"].y - kp["RIGHT_SHOULDER"].y      # Torso original height
                hpa = kp["HEAD"].y - RS_LS[0][1]                        # Head original angle

            # Save 3D angles for graphs [Shoulder & Hip coordinates are anchored in the Z axis]
            out_3d.append([ [kp["LEFT_SHOULDER"].x, kp["RIGHT_SHOULDER"].x, kp["LEFT_ELBOW"].x, kp["RIGHT_ELBOW"].x, kp["LEFT_WRIST"].x, kp["RIGHT_WRIST"].x, kp["LEFT_HIP"].x, kp["RIGHT_HIP"].x, kp["LEFT_KNEE"].x, kp["RIGHT_KNEE"].x, kp["LEFT_FOOT"].x, kp["RIGHT_FOOT"].x], 
                            [kp["LEFT_SHOULDER"].y, kp["RIGHT_SHOULDER"].y, kp["LEFT_ELBOW"].y, kp["RIGHT_ELBOW"].y, kp["LEFT_WRIST"].y, kp["RIGHT_WRIST"].y, kp["LEFT_HIP"].y, kp["RIGHT_HIP"].y, kp["LEFT_KNEE"].y, kp["RIGHT_KNEE"].y, kp["LEFT_FOOT"].y, kp["RIGHT_FOOT"].y], 
                            [kp["LEFT_SHOULDER"].z, kp["RIGHT_SHOULDER"].z, kp["LEFT_ELBOW"].z, kp["RIGHT_ELBOW"].z, kp["LEFT_WRIST"].z, kp["RIGHT_WRIST"].z, kp["LEFT_HIP"].z, kp["RIGHT_HIP"].z, kp["LEFT_KNEE"].z, kp["RIGHT_KNEE"].z, kp["LEFT_FOOT"].z, kp["RIGHT_FOOT"].z]
                        ])

            # Calculate the hip roll angles
            # Current horizontal distance between the 2 shoulders over the distance between them
            adj = (kp["LEFT_SHOULDER"].x - kp["RIGHT_SHOULDER"].x) / np.linalg.norm(RS_LS[:])
            if adj >= 1:                                        # Keeping the ratio less than or equal to 1
                adj = 1
            phi = np.arccos(adj)                                # Arc cos to get the angle
            if kp["RIGHT_SHOULDER"].y < kp["LEFT_SHOULDER"].y:  # If right shoulder is above the left shoulder then the direction of hip roll is reversed.
                phi = phi * -1
            HipRoll = -(phi)

            # Calculate the hip pitch angles
            adj = (kp["RIGHT_HIP"].y - kp["RIGHT_SHOULDER"].y) / torso      # Current height of torso over the original height
            if adj >= 1:                                                    # Keeping the ratio less than or equal to 1
                adj = 1
            phi = np.arccos(adj)                                            # Hip pitch angle for leaning forward is negative
            if np.linalg.norm(RS_LS[:]) - shoulders > 0:                    # If the shoulders are closer to the camera, it indicates a lean forward
                phi = phi * (-1.0)
            HipPitch = phi

            # Calculate the head yaw angles
            d = np.linalg.norm(RS_LS[:]) / 2                                                                                    # Half of initial distance between right and left shoulder

            if (kp["HEAD"].x - kp["RIGHT_SHOULDER"].x) / d >= 0.9 and (kp["HEAD"].x - kp["RIGHT_SHOULDER"].x) / d <= 1.1:       # Estimating the angle to be 0° if the nose
                hy = 0.0                                                                                                        # X coordinate doesn't exceed 10% from each side

            elif (kp["HEAD"].x - kp["RIGHT_SHOULDER"].x) / d < 0.9:                                                             # Angle of looking to the right based on how much
                hy = ((d - (kp["HEAD"].x - kp["RIGHT_SHOULDER"].x)) / d) * -(np.pi / 2)                                         # the nose is approaching the right shoulder.
                if hy <= -np.pi / 2:                                                                                            # Maximum head yaw angle to the right is -90°.
                    hy = -np.pi / 2

            elif (kp["HEAD"].x - kp["RIGHT_SHOULDER"].x) / d > 1.1:                                                             # Angle of looking to the right based on how much
                hy = (((kp["HEAD"].x - kp["RIGHT_SHOULDER"].x) - d) / d) * (np.pi / 2)                                          # the nose is approaching the left shoulder.
                if hy >= np.pi / 2:                                                                                             # Maximum head yaw angle to the left is 90°.
                    hy = np.pi / 2
            HeadYaw = ((hy + 0.067) - (HipRoll * 2.8))                                                                          # Offset by 0.067 appears to make head yaw more accurate

            # Calculate the head pitch angles
            if (hpa / (kp["HEAD"].y - RS_LS[0][1]) >= 0.95) and (hpa / (kp["HEAD"].y - RS_LS[0][1]) <= 1.05):
                hp = 0.0

            elif (hpa / (kp["HEAD"].y - RS_LS[0][1]) < 0.95):
                hp = (((hpa - (kp["HEAD"].y - RS_LS[0][1])) / hpa) * -np.pi/2) - 0.067
                if hp < -np.pi / 6:
                    hp = -np.pi / 6

            elif (hpa / (kp["HEAD"].y - RS_LS[0][1]) > 1.05):
                hp = ((((kp["HEAD"].y - RS_LS[0][1]) - hpa) / hpa) * np.pi/2) - 0.067
                if hp > np.pi / 6:
                    hp = np.pi / 6
            HeadPitch = hp

            # 3D coordinates
            xyz = {'LEFT_SHOULDER': np.column_stack([kp["LEFT_SHOULDER"].x, kp["LEFT_SHOULDER"].y, 0]),
                'RIGHT_SHOULDER': np.column_stack([kp["RIGHT_SHOULDER"].x, kp["RIGHT_SHOULDER"].y, 0]),
                'LEFT_ELBOW': np.column_stack([kp["LEFT_ELBOW"].x, kp["LEFT_ELBOW"].y, kp["LEFT_ELBOW"].z]), 'RIGHT_ELBOW': np.column_stack([kp["RIGHT_ELBOW"].x, kp["RIGHT_ELBOW"].y, kp["RIGHT_ELBOW"].z]),
                'LEFT_WRIST': np.column_stack([kp["LEFT_WRIST"].x, kp["LEFT_WRIST"].y, kp["LEFT_WRIST"].z]), 'RIGHT_WRIST': np.column_stack([kp["RIGHT_WRIST"].x, kp["RIGHT_WRIST"].y, kp["RIGHT_WRIST"].z]),
                'LEFT_HIP': np.column_stack([kp["LEFT_HIP"].x, kp["LEFT_HIP"].y, kp["LEFT_HIP"].z]), 'RIGHT_HIP': np.column_stack([kp["RIGHT_HIP"].x, kp["RIGHT_HIP"].y, kp["RIGHT_HIP"].z]),
                'LEFT_KNEE': np.column_stack([kp["LEFT_KNEE"].x, kp["LEFT_KNEE"].y, kp["LEFT_KNEE"].z]), "RIGHT_KNEE": np.column_stack([kp["RIGHT_KNEE"].x, kp["RIGHT_KNEE"].y, kp["RIGHT_KNEE"].z]),
                'LEFT_FOOT': np.column_stack([kp["LEFT_FOOT"].x, kp["LEFT_FOOT"].y, 0]), "RIGHT_FOOT": np.column_stack([kp["RIGHT_FOOT"].x, kp["RIGHT_FOOT"].y, 0]),
                }

            # 3D vectors
            LS_LE_3D = xyz["LEFT_ELBOW"] - xyz["LEFT_SHOULDER"]
            RS_RE_3D = xyz["RIGHT_ELBOW"] - xyz["RIGHT_SHOULDER"]
            LE_LS_3D = xyz["LEFT_SHOULDER"] - xyz["LEFT_ELBOW"]
            LW_LE_3D = xyz["LEFT_ELBOW"] - xyz["LEFT_WRIST"]
            RE_RS_3D = xyz["RIGHT_SHOULDER"] - xyz["RIGHT_ELBOW"]
            RW_RE_3D = xyz["RIGHT_ELBOW"] - xyz["RIGHT_WRIST"]
            LH_LK_3D = xyz["LEFT_KNEE"] - xyz["LEFT_HIP"]
            LK_LA_3D = xyz["LEFT_FOOT"] - xyz["LEFT_KNEE"]
            RH_RK_3D = xyz["RIGHT_KNEE"] - xyz["RIGHT_HIP"]
            RK_RA_3D = xyz["RIGHT_FOOT"] - xyz["RIGHT_KNEE"]

            ZeroXLeft = xyz["LEFT_ELBOW"] - xyz["LEFT_SHOULDER"]
            ZeroXLeft[0, 0] = 0
            ZeroXRight = xyz["RIGHT_ELBOW"] - xyz["RIGHT_SHOULDER"]
            ZeroXRight[0, 0] = 0

            ZeroXLeftLeg = xyz["LEFT_KNEE"] - xyz["LEFT_HIP"]
            ZeroXLeftLeg[0, 0] = 0
            ZeroXRightLeg = xyz["RIGHT_KNEE"] - xyz["RIGHT_HIP"]
            ZeroXRightLeg[0, 0] = 0

            UpperArmLeft = xyz["LEFT_ELBOW"] - xyz["LEFT_SHOULDER"]
            UpperArmLeft[0, 1] = 0
            UpperArmRight = xyz["RIGHT_ELBOW"] - xyz["RIGHT_SHOULDER"]
            UpperArmRight[0, 1] = 0

            UpperLegLeft = xyz["LEFT_KNEE"] - xyz["LEFT_HIP"]
            UpperLegLeft[0, 1] = 0
            UpperLegRight = xyz["RIGHT_KNEE"] - xyz["RIGHT_HIP"]
            UpperLegRight[0, 1] = 0

            LowerLegLeft = xyz["LEFT_FOOT"] - xyz["LEFT_KNEE"]
            LowerLegLeft[0, 1] = 0
            LowerLegRight = xyz["RIGHT_FOOT"] - xyz["RIGHT_KNEE"]
            LowerLegRight[0, 1] = 0

            if init_step is True:
                LS_LE_3D_init = LS_LE_3D
                RS_RE_3D_init = RS_RE_3D
                ZeroXLeft_init = ZeroXLeft
                ZeroXRight_init = ZeroXRight

            LShoulderRoll = np.arccos((np.dot(LS_LE_3D[0, :], ZeroXLeft[0, :])) / (np.linalg.norm(LS_LE_3D[0, :]) * np.linalg.norm(ZeroXLeft[0, :])))
            RShoulderRoll = -1 * np.arccos((np.dot(RS_RE_3D[0, :], ZeroXRight[0, :])) / (np.linalg.norm(RS_RE_3D[0, :]) * np.linalg.norm(ZeroXRight[0, :])))
            LElbowRoll = -1 * np.arccos((np.dot(LE_LS_3D[0, :], LW_LE_3D[0, :])) / (np.linalg.norm(LE_LS_3D[0, :]) * np.linalg.norm(LW_LE_3D[0, :])))
            RElbowRoll = np.arccos((np.dot(RE_RS_3D[0, :], RW_RE_3D[0, :])) / (np.linalg.norm(RE_RS_3D[0, :]) * np.linalg.norm(RW_RE_3D[0, :])))

            LShoulderPitch = np.arccos((np.dot(UpperArmLeft[0, :], LS_LE_3D[0, :])) / (np.linalg.norm(UpperArmLeft[0, :]) * np.linalg.norm(LS_LE_3D[0, :])))
            if kp["LEFT_SHOULDER"].y > kp["LEFT_ELBOW"].y:
                LShoulderPitch = LShoulderPitch * -1

            RShoulderPitch = np.arccos((np.dot(UpperArmRight[0, :], RS_RE_3D[0, :])) / (np.linalg.norm(UpperArmRight[0, :]) * np.linalg.norm(RS_RE_3D[0, :])))
            if kp["RIGHT_SHOULDER"].y > kp["RIGHT_ELBOW"].y:
                RShoulderPitch = RShoulderPitch * -1
            
            if kp["LEFT_ELBOW"].y - kp["LEFT_WRIST"].y > 0.2 * l2_left:
                ley = -np.pi / 2
            elif kp["LEFT_ELBOW"].y - kp["LEFT_WRIST"].y < 0 and -(kp["LEFT_ELBOW"].y - kp["LEFT_WRIST"].y) > 0.2 * l2_left and LShoulderRoll > 0.7:
                ley = np.pi / 2
            else:
                ley = 0.0
            LElbowYaw = ley

            if kp["RIGHT_ELBOW"].y - kp["RIGHT_WRIST"].y > 0.2 * l2_right:
                rey = np.pi / 2
            elif kp["RIGHT_ELBOW"].y - kp["RIGHT_WRIST"].y < 0 and -(kp["RIGHT_ELBOW"].y - kp["RIGHT_WRIST"].y) > 0.2 * l2_right and RShoulderRoll < -0.7:
                rey = -np.pi / 2
            else:
                rey = 0.0
            RElbowYaw = rey

            # Prevent shoulders from moving when hips move 
            if (HipRoll > 0):
                RShoulderRoll = (RShoulderRoll + HipRoll)
            else:
                LShoulderRoll = (LShoulderRoll + HipRoll)
            RShoulderPitch = (RShoulderPitch - HipPitch)
            LShoulderPitch = (LShoulderPitch - HipPitch)

            # LHipRoll = HipRoll + np.arccos((np.dot(LH_LK_3D[0, :], ZeroXLeftLeg[0, :])) / (np.linalg.norm(LH_LK_3D[0, :]) * np.linalg.norm(ZeroXLeftLeg[0, :])))
            # RHipRoll = HipRoll + np.arccos((np.dot(RH_RK_3D[0, :], ZeroXRightLeg[0, :])) / (np.linalg.norm(RH_RK_3D[0, :]) * np.linalg.norm(ZeroXRightLeg[0, :])))
            # LHipPitch = HipPitch + np.arcsin((np.dot(UpperLegLeft[0, :], LH_LK_3D[0, :])) / (np.linalg.norm(UpperLegLeft[0, :]) * np.linalg.norm(LH_LK_3D[0, :])))
            # RHipPitch = HipPitch + np.arcsin((np.dot(UpperLegRight[0, :], RH_RK_3D[0, :])) / (np.linalg.norm(UpperLegRight[0, :]) * np.linalg.norm(RH_RK_3D[0, :])))

            # LKneePitch = np.arcsin((np.dot(LK_LA_3D[0, :], LowerLegLeft[0, :])) / (np.linalg.norm(LK_LA_3D[0, :]) * np.linalg.norm(LowerLegLeft[0, :])))
            # RKneePitch = np.arcsin((np.dot(RK_RA_3D[0, :], LowerLegRight[0, :])) / (np.linalg.norm(RK_RA_3D[0, :]) * np.linalg.norm(LowerLegRight[0, :])))
            
            curr_time = cap.get(cv2.CAP_PROP_POS_MSEC)/1000 + 1/cap.get(cv2.CAP_PROP_FPS)
            angles = [LShoulderRoll, LElbowRoll, RShoulderRoll, RElbowRoll, HeadYaw, HeadPitch, LShoulderPitch, RShoulderPitch, LElbowYaw, RElbowYaw, HipRoll, HipPitch, 0, 0, 0, 0, 0, 0, 0.5, 0.5, 0.5, 0.5]
            
            for i, a in zip(list_range, angles):
                sample[i].append(a)

            if curr_time - add_time >= min_time_delta:  
                add_time = curr_time
                temp = []
                for arr in sample:
                    temp.append(statistics.mean(arr))
                    arr.clear()
                    
                AngleHuman.append(temp)
                Time.append(curr_time)

            if (curr_time == prev_time):
                curr_time = curr_time + 1/cap.get(cv2.CAP_PROP_FPS)
            prev_time = (curr_time)
            
            if init_step is True:
                init_step = False
                

    if no_video is False:
        AngleHumanRaw           = np.array(AngleHuman).T
        AngleHumanK3T05G15      = np.array(AngleHuman).T
        AngleHumanK3T10G15      = np.array(AngleHuman).T
        AngleHumanK3T15G15      = np.array(AngleHuman).T
        AngleHumanK3T10G05      = np.array(AngleHuman).T
        AngleHumanK3T10G10      = np.array(AngleHuman).T
        AngleHuman123           = np.array(AngleHuman).T
        AngleHuman1312          = np.array(AngleHuman).T
        AngleHuman1518          = np.array(AngleHuman).T
        AngleHumanK3T05G151518  = np.array(AngleHuman).T
        AngleHumanK3T15G151518  = np.array(AngleHuman).T
        AngleHumanK3T15G101518  = np.array(AngleHuman).T

        for j in range(len(AngleHumanK3T05G15)):
            AngleHumanK3T05G15[j]       = fil.blf(AngleHumanK3T05G15[j], k=3, sigma_g=0.5, sigma_t=1.5)
            AngleHumanK3T10G15[j]       = fil.blf(AngleHumanK3T10G15[j], k=3, sigma_g=1.0, sigma_t=1.5)
            AngleHumanK3T15G15[j]       = fil.blf(AngleHumanK3T15G15[j], k=3, sigma_g=1.5, sigma_t=1.5)
            AngleHumanK3T10G05[j]       = fil.blf(AngleHumanK3T10G05[j], k=3, sigma_g=1.0, sigma_t=0.5)
            AngleHumanK3T10G10[j]       = fil.blf(AngleHumanK3T10G10[j], k=3, sigma_g=1.0, sigma_t=1.0)
            AngleHuman123[j]            = fil.wma(AngleHuman123[j], weights=[1, 2, 3])
            AngleHuman1312[j]           = fil.wma(AngleHuman1312[j], weights=[1, 3, 12])
            AngleHuman1518[j]           = fil.wma(AngleHuman1518[j], weights=[1, 5, 18])
            AngleHumanK3T05G151518[j]   = fil.wma(fil.blf(AngleHumanK3T05G151518[j], k=3, sigma_g=0.5, sigma_t=1.5), weights=[1, 5, 18])
            AngleHumanK3T15G151518[j]   = fil.wma(fil.blf(AngleHumanK3T15G151518[j], k=3, sigma_g=1.5, sigma_t=1.5), weights=[1, 5, 18])
            AngleHumanK3T15G101518[j]   = fil.wma(fil.blf(AngleHumanK3T15G101518[j], k=3, sigma_g=1.5, sigma_t=1.0), weights=[1, 5, 18])
            
        AngleHumanRaw           = np.insert(arr=AngleHumanRaw, obj=0, values=np.array(Time), axis=0)
        AngleHumanK3T05G15      = np.insert(arr=AngleHumanK3T05G15, obj=0, values=np.array(Time), axis=0)
        AngleHumanK3T10G15      = np.insert(arr=AngleHumanK3T10G15, obj=0, values=np.array(Time), axis=0)
        AngleHumanK3T15G15      = np.insert(arr=AngleHumanK3T15G15, obj=0, values=np.array(Time), axis=0)
        AngleHumanK3T10G05      = np.insert(arr=AngleHumanK3T10G05, obj=0, values=np.array(Time), axis=0)
        AngleHumanK3T10G10      = np.insert(arr=AngleHumanK3T10G10, obj=0, values=np.array(Time), axis=0)
        AngleHuman123           = np.insert(arr=AngleHuman123, obj=0, values=np.array(Time), axis=0)
        AngleHuman1312          = np.insert(arr=AngleHuman1312, obj=0, values=np.array(Time), axis=0)
        AngleHuman1518          = np.insert(arr=AngleHuman1518, obj=0, values=np.array(Time), axis=0)
        AngleHumanK3T05G151518  = np.insert(arr=AngleHumanK3T05G151518, obj=0, values=np.array(Time), axis=0)
        AngleHumanK3T15G151518  = np.insert(arr=AngleHumanK3T15G151518, obj=0, values=np.array(Time), axis=0)
        AngleHumanK3T15G101518  = np.insert(arr=AngleHumanK3T15G101518, obj=0, values=np.array(Time), axis=0)
        
        AngleHumanRaw           = np.ndarray.tolist(AngleHumanRaw.T)
        AngleHumanK3T05G15      = np.ndarray.tolist(AngleHumanK3T05G15.T)
        AngleHumanK3T10G15      = np.ndarray.tolist(AngleHumanK3T10G15.T)
        AngleHumanK3T15G15      = np.ndarray.tolist(AngleHumanK3T15G15.T)
        AngleHumanK3T10G05      = np.ndarray.tolist(AngleHumanK3T10G05.T)
        AngleHumanK3T10G10      = np.ndarray.tolist(AngleHumanK3T10G10.T)
        AngleHuman123           = np.ndarray.tolist(AngleHuman123.T)
        AngleHuman1312          = np.ndarray.tolist(AngleHuman1312.T)
        AngleHuman1518          = np.ndarray.tolist(AngleHuman1518.T)
        AngleHumanK3T05G151518  = np.ndarray.tolist(AngleHumanK3T05G151518.T)
        AngleHumanK3T15G151518  = np.ndarray.tolist(AngleHumanK3T15G151518.T)
        AngleHumanK3T15G101518  = np.ndarray.tolist(AngleHumanK3T15G101518.T)
        
        if write is not None:
            # print(gesture[:-4] +  r"_mb.csv")
            # with open(os.path.expanduser("~") + r"/pepper-motion-mimicking/csv/gestures/" + args.name + r".csv", 'w', newline='') as f:
            # with open(gesture[:-4] + r"_mb.csv", 'w', newline='') as f:
            with open(write["gesture"], 'w', newline='') as f:
                w = csv.writer(f, delimiter=',', quotechar='"', quoting=csv.QUOTE_MINIMAL)
                w.writerow(filteredAngles[0])
                # for i in AngleHumanRaw:
                for i in AngleHumanK3T05G151518:
                    w.writerow(i)

            # with open(os.path.expanduser("~") + r"/pepper-motion-mimicking/csv/analysis/" + args.name + r"_analysis.csv", 'w', newline='') as f:
            # with open(gesture[:-4] + r"_mb_analysis.csv", 'w', newline='') as f:
            with open(write["analysis"], 'w', newline='') as f:
            
                w = csv.writer(f, delimiter=',', quotechar='"', quoting=csv.QUOTE_MINIMAL)
                w.writerow('')
                for i in AngleHumanK3T05G15:
                    w.writerow(i)
                w.writerow('')
                for i in AngleHumanK3T10G15:
                    w.writerow(i)
                w.writerow('')
                for i in AngleHumanK3T15G15:
                    w.writerow(i)
                w.writerow('')
                for i in AngleHumanK3T10G05:
                    w.writerow(i)
                w.writerow('')
                for i in AngleHumanK3T10G10:
                    w.writerow(i)
                w.writerow('')
                for i in AngleHuman123:
                    w.writerow(i)
                w.writerow('')
                for i in AngleHuman1312:
                    w.writerow(i)
                w.writerow('')
                for i in AngleHuman1518:
                    w.writerow(i)
                w.writerow('')
                for i in AngleHumanK3T05G151518:
                    w.writerow(i)
                w.writerow('')
                for i in AngleHumanK3T15G151518:
                    w.writerow(i)
                w.writerow('')
                for i in AngleHumanK3T15G101518:
                    w.writerow(i)
                    
            write_3d = []
            # with open(os.path.expanduser("~") + r"/pepper-motion-mimicking/csv/scatter/" + args.name + r"_coordinates.csv", 'w', newline='') as f:
            # with open(gesture[:-4] + r"_mb_coordinates.csv", 'w', newline='') as f:
                # /media/finn/Expansion/wd/pepper-motion-mimicking/videos/pose-videos/wave.mp4_analysis.csv
            with open(write["scatter"], 'w', newline='') as f:
                w = csv.writer(f, delimiter=',', quotechar='"', quoting=csv.QUOTE_MINIMAL)
                if writeScatter is True:
                    for i in range(len(out_3d_labels)):
                        write_3d.append(out_3d_labels[i])
                        x = ['x']
                        y = ['y']
                        z = ['z']
                        for j in range(len(out_3d)):
                            x.append(out_3d[j][0][i])
                            y.append(out_3d[j][1][i])
                            z.append(out_3d[j][2][i])
                        write_3d[i].append(x)
                        write_3d[i].append(y)
                        write_3d[i].append(z)
                
                    for x in write_3d:
                        for y in x:
                            w.writerow(y)


def mediapipe(gesture, conf, write=None):
    with open(".repopath", "r") as f:
        projdir = Path(f.read())

    try:
        args.config = projdir / "config/pepper.yaml"
        stream = open(args.config, 'r')
        conf = yaml.safe_load(stream)
        stream.close()
    except FileNotFoundError:
        print("Could not find config file")
        return

    # for gesture in args.name:
    #     full_gesture = gesture
    #     if not os.path.isfile(full_gesture):
    #         full_gesture = projdir / f"videos/pose-videos/{gesture}"
    #     if not os.path.isfile(full_gesture):
    #         print(f"{full_gesture} not found")
    #         args.name.remove(gesture)
    #         continue
    #     print(full_gesture)

# # model_path_lite = '/home/finn/Downloads/BlazePose/pose_landmarker_lite.task'
#         # model_path_full = '/home/finn/Downloads/BlazePose/pose_landmarker_full.task' # Often the default
#         # model_path_heavy = '/home/finn/Downloads/BlazePose/pose_landmarker_heavy.task'

#         # print("Using Lite model")
#         # base_options_lite = python.BaseOptions(model_asset_path=model_path_lite)
#         # options_lite = vision.PoseLandmarkerOptions(base_options=base_options_lite)
#         # detector_lite = vision.PoseLandmarker.create_from_options(options_lite)

#         # print("Using Full model")
#         # base_options_full = python.BaseOptions(model_asset_path=model_path_full)
#         # options_full = vision.PoseLandmarkerOptions(base_options=base_options_full)
#         # detector_full = vision.PoseLandmarker.create_from_options(options_full)


#         # print("Using Heavy model")
#         # base_options_heavy = python.BaseOptions(model_asset_path=model_path_heavy)
#         # options_heavy = vision.PoseLandmarkerOptions(base_options=base_options_heavy)
#         # detector_heavy = vision.PoseLandmarker.create_from_options(options_heavy)  
#         # while cap.isOpened():
#             # success, frame = cap.read()
#             # if not success:
#             #     break

#             # rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
#             # image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
#             # results = detector_full.detect(image)
#             # annotated_frame_bgr = frame.copy()

#             # keypoint_list = []
#             # keypoint_xy = []

#             # image_height, image_width, _ = rgb_frame.shape


#             # if results.pose_landmarks:
#             #     for pose_landmarks_for_person in results.pose_landmarks:
#             #         landmarks_proto = landmark_pb2.NormalizedLandmarkList()
#             #         for landmark in pose_landmarks_for_person:
#             #             landmarks_proto.landmark.add(
#             #                 x=landmark.x,
#             #                 y=landmark.y,
#             #                 z=landmark.z,
#             #                 visibility=landmark.visibility if hasattr(landmark, 'visibility') else 0.0,
#             #                 presence=landmark.presence if hasattr(landmark, 'presence') else 0.0
#             #             )
#             #             keypoint_xy.append([image_width * landmark.x, image_height * landmark.y, landmark.z])
#             #             keypoint_list.append([mmpp * image_width * landmark.x, mmpp * image_height * landmark.y, mmpp * image_height * landmark.z])

#             #         mp.solutions.drawing_utils.draw_landmarks(
#             #             image=annotated_frame_bgr,
#             #             landmark_list=landmarks_proto, # Pass the converted protobuf object here
#             #             connections=mp.solutions.pose.POSE_CONNECTIONS,
#             #             landmark_drawing_spec=mp.solutions.drawing_styles.get_default_pose_landmarks_style()
#             #         )

#             kp = {}
#             xy = {}
#             for names in range(len(kp_list)):
#                 try:
#                     # kp[names] = Coordinates(x=results.pose_landmarks.landmark[kp_landmark].x * image_width, y=results.pose_landmarks.landmark[kp_landmark].y * image_height)
#                     # xy[names] = np.column_stack([results.pose_landmarks.landmark[kp_landmark].x * image_width, results.pose_landmarks.landmark[kp_landmark].y * image_height])
#                     # kp[kp_list[names]] = Coordinates(x=np.float64(step[names][0]), y=np.float64(step[names][1]), z=np.float64(step[names][2]))
#                     # kp[kp_list[names]] = [np.float64(step[names][0]), np.float64(step[names][1]), np.float64(step[names][2])]
#                     # Save 3D angles for graphs [Shoulder & Hip coordinates are anchored in the Z axis]

#                     kp[kp_list[names]] = [np.float64(step[names][0]) * mmpp, np.float64(step[names][1]) * mmpp, np.float64(step[names][2]) * mmpu]
#                     xy[kp_list[names]] = np.column_stack([step[names][0], step[names][1], step[names][2]])
#                     cap_fail = False

#                 except AttributeError:
#                     cap_fail = True
#             # for x, y in zip(landmark_list, keypoint_list):
#             #     kp[x] = y
#             # for x, y in zip(landmark_list, keypoint_xy):
#             #     kp_xy[x] = y

#             # torso_point_xy =    [
#             #                         (((kp_xy["LEFT_SHOULDER"][0] + kp_xy["RIGHT_SHOULDER"][0]) / 2) + ((kp_xy["LEFT_HIP"][0] + kp_xy["RIGHT_HIP"][0]) / 2)) / 2, 
#             #                         (((kp_xy["LEFT_HIP"][1] + kp_xy["LEFT_SHOULDER"][1]) / 2) + ((kp_xy["RIGHT_HIP"][1] + kp_xy["RIGHT_SHOULDER"][1]) / 2)) / 2,
#             #                         (((kp_xy["LEFT_HIP"][2] + kp_xy["RIGHT_SHOULDER"][2]) / 2) + ((kp_xy["RIGHT_HIP"][2] + kp_xy["LEFT_SHOULDER"][2]) / 2)) / 2
#             #                     ]
            


    # Filters class
    fil = filters.Filters(motion_name=gesture, joint_information=conf["joint_information"], motion_settings=conf["motion_settings"])
    
    # MediaPipe Pose
    mp_drawing = mp.solutions.drawing_utils
    mp_pose = mp.solutions.pose

    webcam_cap = 0
    
    writeAnalysis = True
    writeScatter = True

    # Input the video
    pose = mp_pose.Pose(
        min_detection_confidence=0.5, min_tracking_confidence=0.5)

    cap = cv2.VideoCapture(gesture)
    no_video = True
    
    # STATIC VARS
    init_step = True                # Boolean tracks if frame is the initial frame for base joint coordinates
    cap_fail = False                # Boolean set true if essential joints aren't initially present

    # Keypoint lists
    kp_list =   [
                [   mp_pose.PoseLandmark.LEFT_SHOULDER,
                    mp_pose.PoseLandmark.RIGHT_SHOULDER,
                    mp_pose.PoseLandmark.LEFT_ELBOW,
                    mp_pose.PoseLandmark.RIGHT_ELBOW,
                    mp_pose.PoseLandmark.LEFT_WRIST,
                    mp_pose.PoseLandmark.RIGHT_WRIST,
                    mp_pose.PoseLandmark.LEFT_HIP,
                    mp_pose.PoseLandmark.RIGHT_HIP,
                    mp_pose.PoseLandmark.LEFT_KNEE,
                    mp_pose.PoseLandmark.RIGHT_KNEE,
                    mp_pose.PoseLandmark.LEFT_ANKLE,
                    mp_pose.PoseLandmark.RIGHT_ANKLE,
                    mp_pose.PoseLandmark.NOSE] ,
                [   "LEFT_SHOULDER",
                    "RIGHT_SHOULDER",
                    "LEFT_ELBOW",
                    "RIGHT_ELBOW",
                    "LEFT_WRIST",
                    "RIGHT_WRIST",
                    "LEFT_HIP",
                    "RIGHT_HIP",
                    "LEFT_KNEE",
                    "RIGHT_KNEE",
                    "LEFT_ANKLE",
                    "RIGHT_ANKLE",
                    "NOSE"]
                ]

    AngleHuman = []
    Time = []

    list_range = range(0, 18, 1)
    sample = [[] for _ in list_range]

    # Angle names for exporting to CSV
    filteredAngles = [['Time', 'LShoulderRoll', 'LElbowRoll', 'RShoulderRoll', 'RElbowRoll', 'HeadYaw', 'HeadPitch', 'LShoulderPitch', 'RShoulderPitch', 'LElbowYaw', 'RElbowYaw', 'HipRoll', 'HipPitch', 'LHipRoll', 'RHipRoll', 'LHipPitch', 'RHipPitch', 'LKneePitch', 'RKneePitch']]
    
    # For mapping 3D coordinates: First set unfiltered, second is filtered for comparison
    # out_3d = [[['LeftShoulder'], ['RightShoulder'], ['LeftElbow'], ['RightElbow'], ['LeftWrist'], ['RightWrist'], ['LeftHip'], ['RightHip'], 
    #         ['LeftShoulderF'], ['RightShoulderF'], ['LeftElbowF'], ['RightElbowF'], ['LeftWristF'], ['RightWristF'], ['LeftHipF'], ['RightHipF']]]
    out_3d_labels = [[['LeftShoulder']], [['RightShoulder']], [['LeftElbow']], [['RightElbow']], [['LeftWrist']], [['RightWrist']], [['LeftHip']], [['RightHip']], [['LeftKnee']], [['RightKnee']], [['LeftAnkle']], [['RightAnkle']]]
    out_3d = []
    add_time = 0
    prev_time = 0

    # Loop for each frame
    while (cap.isOpened()):
        success, image = cap.read()
        if not success:
            break
        no_video = False

        if type(image) == type(None):
            break

        # Convert the BGR image to RGB.
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        # To improve performance, optionally mark the image as not writeable to
        # pass by reference.
        image.flags.writeable = False
        results = pose.process(image)

        # Draw the pose annotation on the image.
        image.flags.writeable = True
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        mp_drawing.draw_landmarks(
            image, results.pose_landmarks, mp_pose.POSE_CONNECTIONS)
        cv2.imshow('MediaPipe Pose', image)
        if cv2.waitKey(int(cap.get(cv2.CAP_PROP_FPS))) & 0xFF == 27:
            break

        # Get the pose coordinates of each landmark
        image_height, image_width, _ = image.shape # Normalize the reference frame according to the resolution of the video.

        kp_iterator = iter(kp_list[0])
        name_iterator = iter(kp_list[1])
        kp = {}
        xy = {}
        while ((kp_landmark := next(kp_iterator, None)) is not None) and ((names := next(name_iterator, None)) is not None):
            try:
                kp[names] = Coordinates(x=results.pose_landmarks.landmark[kp_landmark].x * image_width, y=results.pose_landmarks.landmark[kp_landmark].y * image_height)
                xy[names] = np.column_stack([results.pose_landmarks.landmark[kp_landmark].x * image_width, results.pose_landmarks.landmark[kp_landmark].y * image_height])
                cap_fail = False
            except AttributeError:
                cap_fail = True

        # If any essentail keypoints have failed to be identified, try again
        if cap_fail == True:
            cap_fail = False
        else:

            # Calculate each body segment vector in 2D
            LS_LE = xy["LEFT_ELBOW"] - xy["LEFT_SHOULDER"]      # Left Shoulder to Left Elbow
            LE_LS = xy["LEFT_SHOULDER"] - xy["LEFT_ELBOW"]      # Left Elbow to Left Shoulder
            LW_LE = xy["LEFT_ELBOW"] - xy["LEFT_WRIST"]         # Left Wrist to Left Elbow
            LS_LH = xy["LEFT_HIP"] - xy["LEFT_SHOULDER"]        # Left Shoulder to Left Hip

            RS_RE = xy["RIGHT_ELBOW"] - xy["RIGHT_SHOULDER"]    # Right Shoulder to Right Elbow
            RE_RS = xy["RIGHT_SHOULDER"] - xy["RIGHT_ELBOW"]    # Right Elbow to Right Shoulder
            RW_RE = xy["RIGHT_ELBOW"] - xy["RIGHT_WRIST"]       # Right Wrist to Right Elbow
            RS_RH = xy["RIGHT_HIP"] - xy["RIGHT_SHOULDER"]      # Right Shoulder to Right Hip

            RS_LS = xy["LEFT_SHOULDER"] - xy["RIGHT_SHOULDER"]  # Right Shoulder to Left Shoulder

            LK_LH = xy["LEFT_HIP"] - xy["LEFT_KNEE"]            # Left Knee to Left Hip
            LH_LK = xy["LEFT_KNEE"] - xy["LEFT_HIP"]            # Left Hip to Left Knee
            LA_LK = xy["LEFT_KNEE"] - xy["LEFT_ANKLE"]          # Left Ankle to Left Knee
            LK_LA = xy["LEFT_ANKLE"] - xy["LEFT_KNEE"]          # Left Knee to Left Ankle

            RK_RH = xy["RIGHT_HIP"] - xy["RIGHT_KNEE"]          # Right Knee to Right Hip
            RH_RK = xy["RIGHT_KNEE"] - xy["RIGHT_HIP"]          # Right Hip to Right Knee
            RA_RK = xy["RIGHT_KNEE"] - xy["RIGHT_ANKLE"]        # Right Ankle to Right Knee
            RK_RA = xy["RIGHT_ANKLE"] - xy["RIGHT_KNEE"]        # Right Knee to Right Ankle

            RK_LK = xy["LEFT_KNEE"] - xy["RIGHT_KNEE"]          # Left Knee to Right Knee        
            
            if init_step is True:
                l1_left = np.linalg.norm(LE_LS[:])  # Upper left arm
                l2_left = np.linalg.norm(LW_LE[:])  # Lower left arm
                l3_left = np.linalg.norm(LS_LH[:])  # Left torso
                l4_left = np.linalg.norm(LK_LH[:])  # Upper left leg
                l5_left = np.linalg.norm(LA_LK[:])  # Lower left leg

                l1_right = np.linalg.norm(RE_RS[:])  # Upper right arm
                l2_right = np.linalg.norm(RW_RE[:])  # Lower right arm
                l3_right = np.linalg.norm(RS_RH[:])  # Right torso
                l4_right = np.linalg.norm(RK_RH[:])  # Upper Right leg
                l5_right = np.linalg.norm(RA_RK[:])  # Lower Right leg

                shoulders = np.linalg.norm(RS_LS[:])                    # Shouler original width
                torso = kp["RIGHT_HIP"].y - kp["RIGHT_SHOULDER"].y      # Torso original height
                hpa = kp["NOSE"].y - RS_LS[0][1]                        # Head original angle

            # Using Taylor's algorithm to calculate the depth between two orthographic projected points
            # Calculate depth between left shoulder and left elbow
            dz = (l1_left ** 2) - (((kp["LEFT_SHOULDER"].x - kp["LEFT_ELBOW"].x) ** 2) + ((kp["LEFT_SHOULDER"].y - kp["LEFT_ELBOW"].y) ** 2))
            if dz <= 0.0:
                dz = 0.0
            kp["LEFT_ELBOW"].z = math.sqrt(dz)
                

            # Calculate depth between right shoulder and right elbow
            dz = (l1_right ** 2) - (((kp["RIGHT_SHOULDER"].x - kp["RIGHT_ELBOW"].x) ** 2) + ((kp["RIGHT_SHOULDER"].y - kp["RIGHT_ELBOW"].y) ** 2))
            if dz <= 0.0:
                dz = 0.0
            kp["RIGHT_ELBOW"].z = math.sqrt(dz)

            # Calculate depth between left elbow and left wrist
            dz = (l2_left ** 2) - (((kp["LEFT_ELBOW"].x - kp["LEFT_WRIST"].x) ** 2) + ((kp["LEFT_ELBOW"].y - kp["LEFT_WRIST"].y) ** 2))
            if dz <= 0.0:
                dz = 0.0
            kp["LEFT_WRIST"].z = math.sqrt(dz) + kp["LEFT_ELBOW"].z

            # Calculate depth between right elbow and right wrist
            dz = (l2_right ** 2) - (((kp["RIGHT_ELBOW"].x - kp["RIGHT_WRIST"].x) ** 2) + ((kp["RIGHT_ELBOW"].y - kp["RIGHT_WRIST"].y) ** 2))
            if dz <= 0.0:
                dz = 0.0
            kp["RIGHT_WRIST"].z = math.sqrt(dz) + kp["RIGHT_ELBOW"].z
            
            # Calculate depth between left hip and left shoulder
            dz = (l3_left ** 2) - (((kp["LEFT_SHOULDER"].x - kp["LEFT_HIP"].x) ** 2) + ((kp["LEFT_SHOULDER"].y - kp["LEFT_HIP"].y) ** 2))
            if dz <= 0.0:
                dz = 0.0
            kp["LEFT_SHOULDER"].z = math.sqrt(dz)
            
            # Calculate depth between right hip and right shoulder
            dz = (l3_right ** 2) - (((kp["RIGHT_SHOULDER"].x - kp["RIGHT_HIP"].x) ** 2) + ((kp["RIGHT_SHOULDER"].y - kp["RIGHT_HIP"].y) ** 2))
            if dz <= 0.0:
                dz = 0.0
            kp["RIGHT_SHOULDER"].z = math.sqrt(dz)

            # Calculate depth between right knee and right hip
            dz = (l4_left ** 2) - (((kp["LEFT_HIP"].x - kp["LEFT_KNEE"].x) ** 2) + ((kp["LEFT_HIP"].y - kp["LEFT_KNEE"].y) ** 2))
            if dz <= 0.0:
                dz = 0.0
            kp["LEFT_HIP"].z = math.sqrt(dz)

            # Calculate depth between right knee and right hip
            dz = (l4_right ** 2) - (((kp["RIGHT_HIP"].x - kp["RIGHT_KNEE"].x) ** 2) + ((kp["RIGHT_HIP"].y - kp["RIGHT_KNEE"].y) ** 2))
            if dz <= 0.0:
                dz = 0.0
            kp["RIGHT_HIP"].z = math.sqrt(dz)

            # Calculate depth between right ankle and right knee
            dz = (l5_left ** 2) - (((kp["LEFT_KNEE"].x - kp["LEFT_ANKLE"].x) ** 2) + ((kp["LEFT_KNEE"].y - kp["LEFT_ANKLE"].y) ** 2))
            if dz <= 0.0:
                dz = 0.0
            kp["LEFT_KNEE"].z = math.sqrt(dz)

            # Calculate depth between right ankle and right knee
            dz = (l5_right ** 2) - (((kp["RIGHT_KNEE"].x - kp["RIGHT_ANKLE"].x) ** 2) + ((kp["RIGHT_KNEE"].y - kp["RIGHT_ANKLE"].y) ** 2))
            if dz <= 0.0:
                dz = 0.0
            kp["RIGHT_KNEE"].z = math.sqrt(dz)

            # Save 3D angles for graphs [Shoulder & Hip coordinates are anchored in the Z axis]
            out_3d.append([ [kp["LEFT_SHOULDER"].x, kp["RIGHT_SHOULDER"].x, kp["LEFT_ELBOW"].x, kp["RIGHT_ELBOW"].x, kp["LEFT_WRIST"].x, kp["RIGHT_WRIST"].x, kp["LEFT_HIP"].x, kp["RIGHT_HIP"].x, kp["LEFT_KNEE"].x, kp["RIGHT_KNEE"].x, kp["LEFT_ANKLE"].x, kp["RIGHT_ANKLE"].x], 
                            [kp["LEFT_SHOULDER"].y, kp["RIGHT_SHOULDER"].y, kp["LEFT_ELBOW"].y, kp["RIGHT_ELBOW"].y, kp["LEFT_WRIST"].y, kp["RIGHT_WRIST"].y, kp["LEFT_HIP"].y, kp["RIGHT_HIP"].y, kp["LEFT_KNEE"].y, kp["RIGHT_KNEE"].y, kp["LEFT_ANKLE"].y, kp["RIGHT_ANKLE"].y], 
                            [kp["LEFT_SHOULDER"].z, kp["RIGHT_SHOULDER"].z, kp["LEFT_ELBOW"].z, kp["RIGHT_ELBOW"].z, kp["LEFT_WRIST"].z, kp["RIGHT_WRIST"].z, kp["LEFT_HIP"].z, kp["RIGHT_HIP"].z, kp["LEFT_KNEE"].z, kp["RIGHT_KNEE"].z, kp["LEFT_ANKLE"].z, kp["RIGHT_ANKLE"].z]
                        ])

            # Calculate the hip roll angles
            # Current horizontal distance between the 2 shoulders over the distance between them
            adj = (kp["LEFT_SHOULDER"].x - kp["RIGHT_SHOULDER"].x) / np.linalg.norm(RS_LS[:])
            if adj >= 1:                                        # Keeping the ratio less than or equal to 1
                adj = 1
            phi = np.arccos(adj)                                # Arc cos to get the angle
            if kp["RIGHT_SHOULDER"].y < kp["LEFT_SHOULDER"].y:  # If right shoulder is above the left shoulder then the direction of hip roll is reversed.
                phi = phi * -1
            HipRoll = -(phi)

            # Calculate the hip pitch angles
            adj = (kp["RIGHT_HIP"].y - kp["RIGHT_SHOULDER"].y) / torso      # Current height of torso over the original height
            if adj >= 1:                                                    # Keeping the ratio less than or equal to 1
                adj = 1
            phi = np.arccos(adj)                                            # Hip pitch angle for leaning forward is negative
            if np.linalg.norm(RS_LS[:]) - shoulders > 0:                    # If the shoulders are closer to the camera, it indicates a lean forward
                phi = phi * (-1.0)
            HipPitch = phi

            # Calculate the head yaw angles
            d = np.linalg.norm(RS_LS[:]) / 2                                                                                    # Half of initial distance between right and left shoulder

            if (kp["NOSE"].x - kp["RIGHT_SHOULDER"].x) / d >= 0.9 and (kp["NOSE"].x - kp["RIGHT_SHOULDER"].x) / d <= 1.1:       # Estimating the angle to be 0° if the nose
                hy = 0.0                                                                                                        # X coordinate doesn't exceed 10% from each side

            elif (kp["NOSE"].x - kp["RIGHT_SHOULDER"].x) / d < 0.9:                                                             # Angle of looking to the right based on how much
                hy = ((d - (kp["NOSE"].x - kp["RIGHT_SHOULDER"].x)) / d) * -(np.pi / 2)                                         # the nose is approaching the right shoulder.
                if hy <= -np.pi / 2:                                                                                            # Maximum head yaw angle to the right is -90°.
                    hy = -np.pi / 2

            elif (kp["NOSE"].x - kp["RIGHT_SHOULDER"].x) / d > 1.1:                                                             # Angle of looking to the right based on how much
                hy = (((kp["NOSE"].x - kp["RIGHT_SHOULDER"].x) - d) / d) * (np.pi / 2)                                          # the nose is approaching the left shoulder.
                if hy >= np.pi / 2:                                                                                             # Maximum head yaw angle to the left is 90°.
                    hy = np.pi / 2
            HeadYaw = ((hy + 0.067) - (HipRoll * 2.8))                                                                          # Offset by 0.067 appears to make head yaw more accurate

            # Calculate the head pitch angles
            if (hpa / (kp["NOSE"].y - RS_LS[0][1]) >= 0.95) and (hpa / (kp["NOSE"].y - RS_LS[0][1]) <= 1.05):
                hp = 0.0

            elif (hpa / (kp["NOSE"].y - RS_LS[0][1]) < 0.95):
                hp = (((hpa - (kp["NOSE"].y - RS_LS[0][1])) / hpa) * -np.pi/2) - 0.067
                if hp < -np.pi / 6:
                    hp = -np.pi / 6

            elif (hpa / (kp["NOSE"].y - RS_LS[0][1]) > 1.05):
                hp = ((((kp["NOSE"].y - RS_LS[0][1]) - hpa) / hpa) * np.pi/2) - 0.067
                if hp > np.pi / 6:
                    hp = np.pi / 6
            HeadPitch = hp

            # 3D coordinates
            xyz = {'LEFT_SHOULDER': np.column_stack([kp["LEFT_SHOULDER"].x, kp["LEFT_SHOULDER"].y, 0]),
                'RIGHT_SHOULDER': np.column_stack([kp["RIGHT_SHOULDER"].x, kp["RIGHT_SHOULDER"].y, 0]),
                'LEFT_ELBOW': np.column_stack([kp["LEFT_ELBOW"].x, kp["LEFT_ELBOW"].y, kp["LEFT_ELBOW"].z]), 'RIGHT_ELBOW': np.column_stack([kp["RIGHT_ELBOW"].x, kp["RIGHT_ELBOW"].y, kp["RIGHT_ELBOW"].z]),
                'LEFT_WRIST': np.column_stack([kp["LEFT_WRIST"].x, kp["LEFT_WRIST"].y, kp["LEFT_WRIST"].z]), 'RIGHT_WRIST': np.column_stack([kp["RIGHT_WRIST"].x, kp["RIGHT_WRIST"].y, kp["RIGHT_WRIST"].z]),
                'LEFT_HIP': np.column_stack([kp["LEFT_HIP"].x, kp["LEFT_HIP"].y, kp["LEFT_HIP"].z]), 'RIGHT_HIP': np.column_stack([kp["RIGHT_HIP"].x, kp["RIGHT_HIP"].y, kp["RIGHT_HIP"].z]),
                'LEFT_KNEE': np.column_stack([kp["LEFT_KNEE"].x, kp["LEFT_KNEE"].y, kp["LEFT_KNEE"].z]), "RIGHT_KNEE": np.column_stack([kp["RIGHT_KNEE"].x, kp["RIGHT_KNEE"].y, kp["RIGHT_KNEE"].z]),
                'LEFT_ANKLE': np.column_stack([kp["LEFT_ANKLE"].x, kp["LEFT_ANKLE"].y, 0]), "RIGHT_ANKLE": np.column_stack([kp["RIGHT_ANKLE"].x, kp["RIGHT_ANKLE"].y, 0]),
                }

            # 3D vectors
            LS_LE_3D = xyz["LEFT_ELBOW"] - xyz["LEFT_SHOULDER"]
            RS_RE_3D = xyz["RIGHT_ELBOW"] - xyz["RIGHT_SHOULDER"]
            LE_LS_3D = xyz["LEFT_SHOULDER"] - xyz["LEFT_ELBOW"]
            LW_LE_3D = xyz["LEFT_ELBOW"] - xyz["LEFT_WRIST"]
            RE_RS_3D = xyz["RIGHT_SHOULDER"] - xyz["RIGHT_ELBOW"]
            RW_RE_3D = xyz["RIGHT_ELBOW"] - xyz["RIGHT_WRIST"]
            LH_LK_3D = xyz["LEFT_KNEE"] - xyz["LEFT_HIP"]
            LK_LA_3D = xyz["LEFT_ANKLE"] - xyz["LEFT_KNEE"]
            RH_RK_3D = xyz["RIGHT_KNEE"] - xyz["RIGHT_HIP"]
            RK_RA_3D = xyz["RIGHT_ANKLE"] - xyz["RIGHT_KNEE"]

            ZeroXLeft = xyz["LEFT_ELBOW"] - xyz["LEFT_SHOULDER"]
            ZeroXLeft[0, 0] = 0
            ZeroXRight = xyz["RIGHT_ELBOW"] - xyz["RIGHT_SHOULDER"]
            ZeroXRight[0, 0] = 0

            ZeroXLeftLeg = xyz["LEFT_KNEE"] - xyz["LEFT_HIP"]
            ZeroXLeftLeg[0, 0] = 0
            ZeroXRightLeg = xyz["RIGHT_KNEE"] - xyz["RIGHT_HIP"]
            ZeroXRightLeg[0, 0] = 0

            UpperArmLeft = xyz["LEFT_ELBOW"] - xyz["LEFT_SHOULDER"]
            UpperArmLeft[0, 1] = 0
            UpperArmRight = xyz["RIGHT_ELBOW"] - xyz["RIGHT_SHOULDER"]
            UpperArmRight[0, 1] = 0

            UpperLegLeft = xyz["LEFT_KNEE"] - xyz["LEFT_HIP"]
            UpperLegLeft[0, 1] = 0
            UpperLegRight = xyz["RIGHT_KNEE"] - xyz["RIGHT_HIP"]
            UpperLegRight[0, 1] = 0

            LowerLegLeft = xyz["LEFT_ANKLE"] - xyz["LEFT_KNEE"]
            LowerLegLeft[0, 1] = 0
            LowerLegRight = xyz["RIGHT_ANKLE"] - xyz["RIGHT_KNEE"]
            LowerLegRight[0, 1] = 0

            if init_step is True:
                LS_LE_3D_init = LS_LE_3D
                RS_RE_3D_init = RS_RE_3D
                ZeroXLeft_init = ZeroXLeft
                ZeroXRight_init = ZeroXRight

            LShoulderRoll = np.arccos((np.dot(LS_LE_3D[0, :], ZeroXLeft[0, :])) / (np.linalg.norm(LS_LE_3D[0, :]) * np.linalg.norm(ZeroXLeft[0, :])))
            RShoulderRoll = -1 * np.arccos((np.dot(RS_RE_3D[0, :], ZeroXRight[0, :])) / (np.linalg.norm(RS_RE_3D[0, :]) * np.linalg.norm(ZeroXRight[0, :])))
            LElbowRoll = -1 * np.arccos((np.dot(LE_LS_3D[0, :], LW_LE_3D[0, :])) / (np.linalg.norm(LE_LS_3D[0, :]) * np.linalg.norm(LW_LE_3D[0, :])))
            RElbowRoll = np.arccos((np.dot(RE_RS_3D[0, :], RW_RE_3D[0, :])) / (np.linalg.norm(RE_RS_3D[0, :]) * np.linalg.norm(RW_RE_3D[0, :])))

            LShoulderPitch = np.arccos((np.dot(UpperArmLeft[0, :], LS_LE_3D[0, :])) / (np.linalg.norm(UpperArmLeft[0, :]) * np.linalg.norm(LS_LE_3D[0, :])))
            if kp["LEFT_SHOULDER"].y > kp["LEFT_ELBOW"].y:
                LShoulderPitch = LShoulderPitch * -1

            RShoulderPitch = np.arccos((np.dot(UpperArmRight[0, :], RS_RE_3D[0, :])) / (np.linalg.norm(UpperArmRight[0, :]) * np.linalg.norm(RS_RE_3D[0, :])))
            if kp["RIGHT_SHOULDER"].y > kp["RIGHT_ELBOW"].y:
                RShoulderPitch = RShoulderPitch * -1
            
            if kp["LEFT_ELBOW"].y - kp["LEFT_WRIST"].y > 0.2 * l2_left:
                ley = -np.pi / 2
            elif kp["LEFT_ELBOW"].y - kp["LEFT_WRIST"].y < 0 and -(kp["LEFT_ELBOW"].y - kp["LEFT_WRIST"].y) > 0.2 * l2_left and LShoulderRoll > 0.7:
                ley = np.pi / 2
            else:
                ley = 0.0
            LElbowYaw = ley

            if kp["RIGHT_ELBOW"].y - kp["RIGHT_WRIST"].y > 0.2 * l2_right:
                rey = np.pi / 2
            elif kp["RIGHT_ELBOW"].y - kp["RIGHT_WRIST"].y < 0 and -(kp["RIGHT_ELBOW"].y - kp["RIGHT_WRIST"].y) > 0.2 * l2_right and RShoulderRoll < -0.7:
                rey = -np.pi / 2
            else:
                rey = 0.0
            RElbowYaw = rey

            # Prevent shoulders from moving when hips move 
            if (HipRoll > 0):
                RShoulderRoll = (RShoulderRoll + HipRoll)
            else:
                LShoulderRoll = (LShoulderRoll + HipRoll)
            RShoulderPitch = (RShoulderPitch - HipPitch)
            LShoulderPitch = (LShoulderPitch - HipPitch)

            LHipRoll = HipRoll + np.arccos((np.dot(LH_LK_3D[0, :], ZeroXLeftLeg[0, :])) / (np.linalg.norm(LH_LK_3D[0, :]) * np.linalg.norm(ZeroXLeftLeg[0, :])))
            RHipRoll = HipRoll + np.arccos((np.dot(RH_RK_3D[0, :], ZeroXRightLeg[0, :])) / (np.linalg.norm(RH_RK_3D[0, :]) * np.linalg.norm(ZeroXRightLeg[0, :])))
            LHipPitch = HipPitch + np.arcsin((np.dot(UpperLegLeft[0, :], LH_LK_3D[0, :])) / (np.linalg.norm(UpperLegLeft[0, :]) * np.linalg.norm(LH_LK_3D[0, :])))
            RHipPitch = HipPitch + np.arcsin((np.dot(UpperLegRight[0, :], RH_RK_3D[0, :])) / (np.linalg.norm(UpperLegRight[0, :]) * np.linalg.norm(RH_RK_3D[0, :])))

            LKneePitch = np.arcsin((np.dot(LK_LA_3D[0, :], LowerLegLeft[0, :])) / (np.linalg.norm(LK_LA_3D[0, :]) * np.linalg.norm(LowerLegLeft[0, :])))
            RKneePitch = np.arcsin((np.dot(RK_RA_3D[0, :], LowerLegRight[0, :])) / (np.linalg.norm(RK_RA_3D[0, :]) * np.linalg.norm(LowerLegRight[0, :])))
            
            curr_time = cap.get(cv2.CAP_PROP_POS_MSEC)/1000 + 1/cap.get(cv2.CAP_PROP_FPS)
            angles = [LShoulderRoll, LElbowRoll, RShoulderRoll, RElbowRoll, HeadYaw, HeadPitch, LShoulderPitch, RShoulderPitch, LElbowYaw, RElbowYaw, HipRoll, HipPitch, LHipRoll, RHipRoll, LHipPitch, RHipPitch, LKneePitch, RKneePitch]
            
            for i, a in zip(list_range, angles):
                sample[i].append(a)
            

            if curr_time - add_time >= min_time_delta:  
                add_time = curr_time
                temp = []
                for arr in sample:
                    temp.append(statistics.mean(arr))
                    arr.clear()
                    
                AngleHuman.append(temp)
                Time.append(curr_time)

            if (curr_time == prev_time):
                curr_time = curr_time + 1/cap.get(cv2.CAP_PROP_FPS)
            prev_time = (curr_time)
            
            if init_step is True:
                init_step = False
                

    if no_video is False:
        AngleHumanRaw           = np.array(AngleHuman).T
        AngleHumanK3T05G15      = np.array(AngleHuman).T
        AngleHumanK3T10G15      = np.array(AngleHuman).T
        AngleHumanK3T15G15      = np.array(AngleHuman).T
        AngleHumanK3T10G05      = np.array(AngleHuman).T
        AngleHumanK3T10G10      = np.array(AngleHuman).T
        AngleHuman123           = np.array(AngleHuman).T
        AngleHuman1312          = np.array(AngleHuman).T
        AngleHuman1518          = np.array(AngleHuman).T
        AngleHumanK3T05G151518  = np.array(AngleHuman).T
        AngleHumanK3T15G151518  = np.array(AngleHuman).T
        AngleHumanK3T15G101518  = np.array(AngleHuman).T

        for j in range(len(AngleHumanK3T05G15)):
            AngleHumanK3T05G15[j]       = fil.blf(AngleHumanK3T05G15[j], k=3, sigma_g=0.5, sigma_t=1.5)
            AngleHumanK3T10G15[j]       = fil.blf(AngleHumanK3T10G15[j], k=3, sigma_g=1.0, sigma_t=1.5)
            AngleHumanK3T15G15[j]       = fil.blf(AngleHumanK3T15G15[j], k=3, sigma_g=1.5, sigma_t=1.5)
            AngleHumanK3T10G05[j]       = fil.blf(AngleHumanK3T10G05[j], k=3, sigma_g=1.0, sigma_t=0.5)
            AngleHumanK3T10G10[j]       = fil.blf(AngleHumanK3T10G10[j], k=3, sigma_g=1.0, sigma_t=1.0)
            AngleHuman123[j]            = fil.wma(AngleHuman123[j], weights=[1, 2, 3])
            AngleHuman1312[j]           = fil.wma(AngleHuman1312[j], weights=[1, 3, 12])
            AngleHuman1518[j]           = fil.wma(AngleHuman1518[j], weights=[1, 5, 18])
            AngleHumanK3T05G151518[j]   = fil.wma(fil.blf(AngleHumanK3T05G151518[j], k=3, sigma_g=0.5, sigma_t=1.5), weights=[1, 5, 18])
            AngleHumanK3T15G151518[j]   = fil.wma(fil.blf(AngleHumanK3T15G151518[j], k=3, sigma_g=1.5, sigma_t=1.5), weights=[1, 5, 18])
            AngleHumanK3T15G101518[j]   = fil.wma(fil.blf(AngleHumanK3T15G101518[j], k=3, sigma_g=1.5, sigma_t=1.0), weights=[1, 5, 18])
            
        AngleHumanRaw           = np.insert(arr=AngleHumanRaw, obj=0, values=np.array(Time), axis=0)
        AngleHumanK3T05G15      = np.insert(arr=AngleHumanK3T05G15, obj=0, values=np.array(Time), axis=0)
        AngleHumanK3T10G15      = np.insert(arr=AngleHumanK3T10G15, obj=0, values=np.array(Time), axis=0)
        AngleHumanK3T15G15      = np.insert(arr=AngleHumanK3T15G15, obj=0, values=np.array(Time), axis=0)
        AngleHumanK3T10G05      = np.insert(arr=AngleHumanK3T10G05, obj=0, values=np.array(Time), axis=0)
        AngleHumanK3T10G10      = np.insert(arr=AngleHumanK3T10G10, obj=0, values=np.array(Time), axis=0)
        AngleHuman123           = np.insert(arr=AngleHuman123, obj=0, values=np.array(Time), axis=0)
        AngleHuman1312          = np.insert(arr=AngleHuman1312, obj=0, values=np.array(Time), axis=0)
        AngleHuman1518          = np.insert(arr=AngleHuman1518, obj=0, values=np.array(Time), axis=0)
        AngleHumanK3T05G151518  = np.insert(arr=AngleHumanK3T05G151518, obj=0, values=np.array(Time), axis=0)
        AngleHumanK3T15G151518  = np.insert(arr=AngleHumanK3T15G151518, obj=0, values=np.array(Time), axis=0)
        AngleHumanK3T15G101518  = np.insert(arr=AngleHumanK3T15G101518, obj=0, values=np.array(Time), axis=0)
        
        AngleHumanRaw           = np.ndarray.tolist(AngleHumanRaw.T)
        AngleHumanK3T05G15      = np.ndarray.tolist(AngleHumanK3T05G15.T)
        AngleHumanK3T10G15      = np.ndarray.tolist(AngleHumanK3T10G15.T)
        AngleHumanK3T15G15      = np.ndarray.tolist(AngleHumanK3T15G15.T)
        AngleHumanK3T10G05      = np.ndarray.tolist(AngleHumanK3T10G05.T)
        AngleHumanK3T10G10      = np.ndarray.tolist(AngleHumanK3T10G10.T)
        AngleHuman123           = np.ndarray.tolist(AngleHuman123.T)
        AngleHuman1312          = np.ndarray.tolist(AngleHuman1312.T)
        AngleHuman1518          = np.ndarray.tolist(AngleHuman1518.T)
        AngleHumanK3T05G151518  = np.ndarray.tolist(AngleHumanK3T05G151518.T)
        AngleHumanK3T15G151518  = np.ndarray.tolist(AngleHumanK3T15G151518.T)
        AngleHumanK3T15G101518  = np.ndarray.tolist(AngleHumanK3T15G101518.T)


        if write is not None:
            # with open(gesture[:-4] + r"_mp.csv", 'w', newline='') as f:
            with open(write["gesture"], 'w', newline='') as f:
                    w = csv.writer(f, delimiter=',', quotechar='"', quoting=csv.QUOTE_MINIMAL)
                    w.writerow(filteredAngles[0])
                    # for i in AngleHumanRaw:
                    for i in AngleHumanK3T15G101518:
                        w.writerow(i)

            # with open(gesture[:-4] + r"_mp_analysis.csv", 'w', newline='') as f:
            with open(write["analysis"], 'w', newline='') as f:
            
                w = csv.writer(f, delimiter=',', quotechar='"', quoting=csv.QUOTE_MINIMAL)
                w.writerow('')
                for i in AngleHumanK3T05G15:
                    w.writerow(i)
                w.writerow('')
                for i in AngleHumanK3T10G15:
                    w.writerow(i)
                w.writerow('')
                for i in AngleHumanK3T15G15:
                    w.writerow(i)
                w.writerow('')
                for i in AngleHumanK3T10G05:
                    w.writerow(i)
                w.writerow('')
                for i in AngleHumanK3T10G10:
                    w.writerow(i)
                w.writerow('')
                for i in AngleHuman123:
                    w.writerow(i)
                w.writerow('')
                for i in AngleHuman1312:
                    w.writerow(i)
                w.writerow('')
                for i in AngleHuman1518:
                    w.writerow(i)
                w.writerow('')
                for i in AngleHumanK3T05G151518:
                    w.writerow(i)
                w.writerow('')
                for i in AngleHumanK3T15G151518:
                    w.writerow(i)
                w.writerow('')
                for i in AngleHumanK3T15G101518:
                    w.writerow(i)
                    
            write_3d = []
            # with open(gesture[:-4] + r"_mp_coordinates.csv", 'w', newline='') as f:
            with open(write["scatter"], 'w', newline='') as f:
                w = csv.writer(f, delimiter=',', quotechar='"', quoting=csv.QUOTE_MINIMAL)
                if writeScatter is True:
                    for i in range(len(out_3d_labels)):
                        write_3d.append(out_3d_labels[i])
                        x = ['x']
                        y = ['y']
                        z = ['z']
                        for j in range(len(out_3d)):
                            x.append(out_3d[j][0][i])
                            y.append(out_3d[j][1][i])
                            z.append(out_3d[j][2][i])
                        write_3d[i].append(x)
                        write_3d[i].append(y)
                        write_3d[i].append(z)
                
                    for x in write_3d:
                        for y in x:
                            w.writerow(y)

    # Close MediaPipe Pose
    pose.close()
    cap.release()
    
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", type=str, required=True,
                        help="Name of gesture")
    parser.add_argument("--video", type=str, required=True,
                        help="Name of video for gesture (Required for timing)")
    parser.add_argument("--model", type=str, default="MediaPipe",
                        help="Model to use (MediaPipe as default)")
    parser.add_argument("--write", type=bool, default=False,
                        help="Write gesture to CSV")
    parser.add_argument("--analysis", type=bool, default=False,
                        help="Write gesture for joint angle analysis")
    parser.add_argument("--scatter", type=bool, default=False,
                        help="Write gesture for scatter plot visualization")
    parser.add_argument("--config", type=str, default=os.getcwd() + "/config/pepper.yaml",
                        help="Config file location")
    args = parser.parse_args()
    
    write_path = None

    cwd = os.getcwd()
    if platform.system() in  ["Linux", "Darwin"]:
        cwd = cwd.split("/")
        basedir = "/".join(cwd[:cwd.index("multi-robot-motion-mimicking") + 1])
        if args.write == True:
            write_path = {}
            write_path["gesture"] = Path("/".join([basedir, "csv/gestures", args.model.lower(), Path(args.name).stem + ".csv"]))
            write_path["analysis"] = Path("/".join([basedir, "csv/analysis", args.model.lower(), Path(args.name).stem + ".csv"]))
            write_path["scatter"] = Path("/".join([basedir, "csv/scatter", args.model.lower(), Path(args.name).stem + ".csv"]))
    elif platform.system() in  ["Windows"]:
        cwd = cwd.split("\\")
        basedir = "\\".join(cwd[:cwd.index("multi-robot-motion-mimicking") + 1])
        if args.write == True:
            write_path = {}
            write_path["gesture"] = Path("\\".join([basedir, "csv\\gestures", args.model.lower(), Path(args.name).stem + ".csv"]))
            write_path["analysis"] = Path("\\".join([basedir, "csv\\analysis", args.model.lower(), Path(args.name).stem + ".csv"]))
            write_path["scatter"] = Path("\\".join([basedir, "csv\\scatter", args.model.lower(), Path(args.name).stem + ".csv"]))

    # raise KeyboardInterrupt
    stream = open(basedir + "/config/pepper.yaml", 'r')
    conf = yaml.safe_load(stream)
    stream.close()

    if args.model.lower() == "mediapipe":
        mediapipe(args.name, conf, write_path)
    elif args.model.lower() == "alphapose":
        alphapose(args.name, args.video, conf, write_path)
    elif args.model.lower() == "motionbert":
        motionbert(args.name, args.video, conf, write_path)









            # if write is True:
            #     # with open(os.path.expanduser("~") + r"/pepper-motion-mimicking/csv/gestures/" + args.name + r".csv", 'w', newline='') as f:
            #     with open(projdir / Path(f"csv/gestures/{gesture[:-4]}.csv"), 'w', newline='') as f:
            #             w = csv.writer(f, delimiter=',', quotechar='"', quoting=csv.QUOTE_MINIMAL)
            #             w.writerow(filteredAngles[0])
            #             for i in AngleHumanRaw:
            #                 w.writerow(i)

            # if writeAnalysis is True:
            #     # with open(os.path.expanduser("~") + r"/pepper-motion-mimicking/csv/analysis/" + args.name + r"_analysis.csv", 'w', newline='') as f:
            #     with open(projdir / Path(f"csv/analysis/{gesture[:-4]}.csv"), 'w', newline='') as f:
                
            #         w = csv.writer(f, delimiter=',', quotechar='"', quoting=csv.QUOTE_MINIMAL)
            #         w.writerow('')
            #         for i in AngleHumanK3T05G15:
            #             w.writerow(i)
            #         w.writerow('')
            #         for i in AngleHumanK3T10G15:
            #             w.writerow(i)
            #         w.writerow('')
            #         for i in AngleHumanK3T15G15:
            #             w.writerow(i)
            #         w.writerow('')
            #         for i in AngleHumanK3T10G05:
            #             w.writerow(i)
            #         w.writerow('')
            #         for i in AngleHumanK3T10G10:
            #             w.writerow(i)
            #         w.writerow('')
            #         for i in AngleHuman123:
            #             w.writerow(i)
            #         w.writerow('')
            #         for i in AngleHuman1312:
            #             w.writerow(i)
            #         w.writerow('')
            #         for i in AngleHuman1518:
            #             w.writerow(i)
            #         w.writerow('')
            #         for i in AngleHumanK3T05G151518:
            #             w.writerow(i)
            #         w.writerow('')
            #         for i in AngleHumanK3T15G151518:
            #             w.writerow(i)
            #         w.writerow('')
            #         for i in AngleHumanK3T15G101518:
            #             w.writerow(i)
                        
            # if writeScatter is True:
            #     write_3d = []
            #     # with open(os.path.expanduser("~") + r"/pepper-motion-mimicking/csv/scatter/" + args.name + r"_coordinates.csv", 'w', newline='') as f:
            #     with open(projdir / Path(f"csv/scatter/{gesture[:-4]}.csv"), 'w', newline='') as f:
            #         # /media/finn/Expansion/wd/pepper-motion-mimicking/videos/pose-videos/wave.mp4_analysis.csv
            #         w = csv.writer(f, delimiter=',', quotechar='"', quoting=csv.QUOTE_MINIMAL)
            #         if writeScatter is True:
            #             for i in range(len(out_3d_labels)):
            #                 write_3d.append(out_3d_labels[i])
            #                 x = ['x']
            #                 y = ['y']
            #                 z = ['z']
            #                 for j in range(len(out_3d)):
            #                     x.append(out_3d[j][0][i])
            #                     y.append(out_3d[j][1][i])
            #                     z.append(out_3d[j][2][i])
            #                 write_3d[i].append(x)
            #                 write_3d[i].append(y)
            #                 write_3d[i].append(z)
                    
            #             for x in write_3d:
            #                 for y in x:
            #                     w.writerow(y)
            
            