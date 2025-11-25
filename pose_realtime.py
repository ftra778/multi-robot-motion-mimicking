import cv2
import mediapipe as mp
import pandas as pd
import numpy as np
import math
import time
import os
import socket
import threading
import argparse
import json
from dataclasses import dataclass
from pathlib import Path

@dataclass
class Coordinates:
    x: float
    y: float
    z: float = 0.0


def main(args):
    with open(".repopath", "r") as f:
        projdir = Path(f.read())

    # MediaPipe Pose
    mp_drawing = mp.solutions.drawing_utils
    mp_pose = mp.solutions.pose

    mirror = False

    # Input the video
    pose = mp_pose.Pose(
        min_detection_confidence=0.5, min_tracking_confidence=0.5)

    # TimeStamp = [] # Time stamps list in real-time
    prevAngles = []

    init_step = True
    cap_fail = 0
    frame_rate = 90
    prev = 0

    # Keypoint lists
    kp_list =   [
                [   mp_pose.PoseLandmark.LEFT_SHOULDER,
                    mp_pose.PoseLandmark.RIGHT_SHOULDER,
                    mp_pose.PoseLandmark.LEFT_ELBOW,
                    mp_pose.PoseLandmark.RIGHT_ELBOW,
                    mp_pose.PoseLandmark.LEFT_WRIST,
                    mp_pose.PoseLandmark.RIGHT_WRIST,
                    mp_pose.PoseLandmark.LEFT_INDEX,
                    mp_pose.PoseLandmark.RIGHT_INDEX,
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
                    "LEFT_INDEX",
                    "RIGHT_INDEX",
                    "LEFT_HIP",
                    "RIGHT_HIP",
                    "LEFT_KNEE",
                    "RIGHT_KNEE",
                    "LEFT_ANKLE",
                    "RIGHT_ANKLE",
                    "NOSE"]
                ]

    # Circle parameters (for enabling/disabling motion mimicking)
    cap_msg = "3"                   # Text to write to video counting down until gesture mimicking begins
    left = 0                        # Flag checking if left wrist is within left circle region
    right = 0                       # Flag checking if right wrist is within right circle region
    # standby = True                  # Flag indicating whether program is on standby or actively applying landmarks
    cd_time = 3                     # Time to begin countdown
    rad = 30                        # Circle Radii
    thickness = 4                   # Circle Thicknesses
    standby_ratio = {               # Ratio of image size to circle placement when on standby
                        "xl": 0.7,
                        "xr": 0.3,
                        "y": 0.6    
                    }
    active_ratio =  {               # Ratio of image size to circle placement when applying keypoints
                        "xl": 0.7,  
                        "xr": 0.3,
                        "y": 0.3    
                    }
    cd_current = time.time()        # Time indicating most recent identification of wrists being within region
    cd_start = time.time()          # Time indicating start of identification of wrists being within region



    # Connect to python 2.7 client
    IP = args.ip
    PORT = args.port

    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server.bind((IP, PORT))
    print("Listening on port " + str(PORT) + "...")
    server.listen(1)
    conn, addr = server.accept()
    print("Connected to " + str(addr))

    if args.names != "NA":
        list_iter = iter(args.names)

    
    while True:
        try:
            if args.names != "NA":
                gesture = next(list_iter)
                full_gesture = gesture
                if not os.path.isfile(full_gesture):
                    full_gesture = projdir / f"videos/pose-videos/{gesture}"
                if not os.path.isfile(full_gesture):
                    print(f"{full_gesture} not found")
                    args.names.remove(gesture)
                    continue
                
                cap = cv2.VideoCapture(full_gesture)
                standby = False
                
                
            else:
                cap = cv2.VideoCapture(0) # 0 for web camera input
                standby = True

            while cap.isOpened():
                success, image = cap.read()
                if not success:
                    break
                print((1/cap.get(cv2.CAP_PROP_FPS)))
                if cv2.waitKey(int(1000*(1/cap.get(cv2.CAP_PROP_FPS)))) & 0xFF == ord('q'):
                    break

                time_elapsed = time.time() - prev
                # res, image = cap.read()

                if (time_elapsed > 1./frame_rate) or True:
                    prev = time.time()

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
                    
                    # Get the pose coordinates of each landmark
                    image_height, image_width, _ = image.shape # Normalize the reference frame according to the resolution of the video.
                    cv2.putText(image,  
                                cap_msg,  
                                (50, 50),  
                                cv2.FONT_HERSHEY_SIMPLEX, 1,  
                                (0, 0, 255),  
                                2,  
                                cv2.LINE_4) 
                    if standby:
                        cv2.circle(image,(int(image_width * standby_ratio["xl"]), int(image_height * standby_ratio["y"])), rad, (0,((left) * 255),((left - 1) * -255)), thickness)          # Circle for the left hand
                        cv2.circle(image,(int(image_width * standby_ratio["xr"]), int(image_height * standby_ratio["y"])), rad, (0,((right) * 255),((right - 1) * -255)), thickness)        # Circle for the right hand
                    else:
                        cv2.circle(image,(int(image_width * active_ratio["xl"]), int(image_height * active_ratio["y"])), rad, (0, ((left) * 255), ((left - 1) * -255)), thickness)          # Circle for the left hand
                        cv2.circle(image,(int(image_width * active_ratio["xr"]), int(image_height * active_ratio["y"])), rad, (0, ((right) * 255), ((right - 1) * -255)), thickness)        # Circle for the right hand

                    cv2.namedWindow("MediaPipe Pose", cv2.WINDOW_NORMAL)
                    resize = cv2.resize(image, (image_width*2, image_height*2))
                    cv2.moveWindow('MediaPipe Pose', -10, 0)
                    cv2.resizeWindow("MediaPipe Pose", 1800, 1000)
                    cv2.flip(resize, 1)
                    cv2.imshow('MediaPipe Pose', resize)
                    if cv2.waitKey(5) & 0xFF == 27:
                        break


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
                    if not cap_fail:    
                        if standby:
                            # Check if wrists are in circle regions to begin motion mimicking
                            if (((kp["LEFT_INDEX"].x + kp["LEFT_WRIST"].x)/2 > (int(image_width * standby_ratio["xl"]) - rad/2) and (kp["LEFT_INDEX"].x + kp["LEFT_WRIST"].x)/2 < (int(image_width * standby_ratio["xl"]) + rad/2))
                                and ((kp["LEFT_INDEX"].y + kp["LEFT_WRIST"].y)/2 > (int(image_height * standby_ratio["y"]) - rad/2) and (kp["LEFT_INDEX"].y + kp["LEFT_WRIST"].y)/2 < (int(image_height * standby_ratio["y"]) + rad/2))):
                                left = 1
                            else:
                                left = 0
                        
                            if (((kp["RIGHT_INDEX"].x + kp["RIGHT_WRIST"].x)/2 > (int(image_width * standby_ratio["xr"]) - rad/2) and (kp["RIGHT_INDEX"].x + kp["RIGHT_WRIST"].x)/2 < (int(image_width * standby_ratio["xr"]) + rad/2))
                                and ((kp["RIGHT_INDEX"].y + kp["RIGHT_WRIST"].y)/2 > (int(image_height * standby_ratio["y"]) - rad/2) and (kp["RIGHT_INDEX"].y + kp["RIGHT_WRIST"].y)/2 < (int(image_height * standby_ratio["y"]) + rad/2))):
                                right = 1
                            else:
                                right = 0
                                
                            if left > 0 and right > 0:
                                cd_current = time.time()
                            else:
                                cd_current = time.time()
                                cd_start = time.time()
                                
                        else:
                            # Check if wrists are in circle regions to end motion mimicking
                            if (((kp["LEFT_INDEX"].x + kp["LEFT_WRIST"].x)/2 > (int(image_width * active_ratio["xl"]) - rad/2) and (kp["LEFT_INDEX"].x + kp["LEFT_WRIST"].x)/2 < (int(image_width * active_ratio["xl"]) + rad/2))
                                and ((kp["LEFT_INDEX"].y + kp["LEFT_WRIST"].y)/2  > (int(image_height * active_ratio["y"]) - rad/2) and (kp["LEFT_INDEX"].y + kp["LEFT_WRIST"].y)/2 < (int(image_height * active_ratio["y"]) + rad/2))):
                                left = 1
                            else:
                                left = 0
                        
                            if (((kp["RIGHT_INDEX"].x + kp["RIGHT_WRIST"].x)/2 > (int(image_width * active_ratio["xr"]) - rad/2) and (kp["RIGHT_INDEX"].x + kp["RIGHT_WRIST"].x)/2 < (int(image_width * active_ratio["xr"]) + rad/2))
                                and ((kp["RIGHT_INDEX"].y + kp["RIGHT_WRIST"].y)/2 > (int(image_height * active_ratio["y"]) - rad/2) and (kp["RIGHT_INDEX"].y + kp["RIGHT_WRIST"].y)/2 < (int(image_height * active_ratio["y"]) + rad/2))):
                                right = 1
                            else:
                                right = 0
                                
                            if left > 0 and right > 0:
                                cd_current = time.time()
                            else:
                                cd_current = time.time()
                                cd_start = time.time()

                        if cap_fail == 1:
                            cap_fail = 0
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
                            
                            if init_step is True:
                                l1_left = np.linalg.norm(LE_LS[:])  # Upper left arm
                                l2_left = np.linalg.norm(LW_LE[:])  # Lower left arm
                                l3_left = np.linalg.norm(LS_LH[:])  # Left torso

                                l1_right = np.linalg.norm(RE_RS[:])  # Upper right arm
                                l2_right = np.linalg.norm(RW_RE[:])  # Lower right arm
                                l3_right = np.linalg.norm(RS_RH[:])  # Right torso
                                
                                shoulders = np.linalg.norm(RS_LS[:])   # Shouler original width
                                torso = kp["RIGHT_HIP"].y - kp["RIGHT_SHOULDER"].y   # Torso original height
                                hpa = kp["NOSE"].y - RS_LS[0][1]      # Head original angle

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
                            dz2_left = math.sqrt(dz)
                            kp["LEFT_WRIST"].z = dz2_left + kp["LEFT_ELBOW"].z

                            # Calculate depth between right elbow and right wrist
                            dz = (l2_right ** 2) - (((kp["RIGHT_ELBOW"].x - kp["RIGHT_WRIST"].x) ** 2) + ((kp["RIGHT_ELBOW"].y - kp["RIGHT_WRIST"].y) ** 2))
                            if dz <= 0.0:
                                dz = 0.0
                            dz2_right = math.sqrt(dz)
                            kp["RIGHT_WRIST"].z = dz2_right + kp["RIGHT_ELBOW"].z
                            
                            # Calculate depth between left hip and left shoulder
                            dz = (l3_left ** 2) - (((kp["LEFT_SHOULDER"].x - kp["LEFT_HIP"].x) ** 2) + ((kp["LEFT_SHOULDER"].y - kp["LEFT_HIP"].y) ** 2))
                            if dz <= 0.0:
                                dz = 0.0
                            dz3_left = math.sqrt(dz)
                            kp["LEFT_SHOULDER"].z = dz3_left
                            
                            # Calculate depth between right hip and right shoulder
                            dz = (l3_right ** 2) - (((kp["RIGHT_SHOULDER"].x - kp["RIGHT_HIP"].x) ** 2) + ((kp["RIGHT_SHOULDER"].y - kp["RIGHT_HIP"].y) ** 2))
                            if dz <= 0.0:
                                dz = 0.0
                            dz3_right = math.sqrt(dz)
                            kp["RIGHT_SHOULDER"].z = dz3_right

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
                                'LEFT_WRIST': np.column_stack([kp["LEFT_WRIST"].x, kp["LEFT_WRIST"].y, kp["LEFT_WRIST"].z]), 'RIGHT_WRIST': np.column_stack([kp["RIGHT_WRIST"].x, kp["RIGHT_WRIST"].y, kp["RIGHT_WRIST"].z])}

                            # 3D vectors
                            LS_LE_3D = xyz["LEFT_ELBOW"] - xyz["LEFT_SHOULDER"]
                            RS_RE_3D = xyz["RIGHT_ELBOW"] - xyz["RIGHT_SHOULDER"]
                            LE_LS_3D = xyz["LEFT_SHOULDER"] - xyz["LEFT_ELBOW"]
                            LW_LE_3D = xyz["LEFT_ELBOW"] - xyz["LEFT_WRIST"]
                            RE_RS_3D = xyz["RIGHT_SHOULDER"] - xyz["RIGHT_ELBOW"]
                            RW_RE_3D = xyz["RIGHT_ELBOW"] - xyz["RIGHT_WRIST"]

                            ZeroXLeft = xyz["LEFT_ELBOW"] - xyz["LEFT_SHOULDER"]
                            ZeroXLeft[0, 0] = 0
                            ZeroXRight = xyz["RIGHT_ELBOW"] - xyz["RIGHT_SHOULDER"]
                            ZeroXRight[0, 0] = 0

                            UpperArmLeft = xyz["LEFT_ELBOW"] - xyz["LEFT_SHOULDER"]
                            UpperArmLeft[0, 1] = 0
                            UpperArmRight = xyz["RIGHT_ELBOW"] - xyz["RIGHT_SHOULDER"]
                            UpperArmRight[0, 1] = 0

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

                            if kp["RIGHT_ELBOW"].y - kp["RIGHT_WRIST"].y > 0.2 * l2_right:
                                rey = np.pi / 2
                            elif kp["RIGHT_ELBOW"].y - kp["RIGHT_WRIST"].y < 0 and -(kp["RIGHT_ELBOW"].y - kp["RIGHT_WRIST"].y) > 0.2 * l2_right and RShoulderRoll < -0.7:
                                rey = -np.pi / 2
                            else:
                                rey = 0.0
                            RElbowYaw = rey

                            AngleHuman = [LShoulderPitch, RShoulderPitch, RElbowYaw, LElbowYaw, LShoulderRoll, LElbowRoll,
                                        RShoulderRoll, RElbowRoll, HeadYaw, HeadPitch, HipRoll, HipPitch]
                            prevAngles = AngleHuman

                            # Export data to input to Pepper
                            if mirror:
                                # print("Mirrored")
                                angles = {'LShoulderRoll': -RShoulderRoll, 'LElbowRoll': -RElbowRoll,
                                        'RShoulderRoll': -LShoulderRoll, 'RElbowRoll': -LElbowRoll, 'HeadYaw': -HeadYaw,
                                        'HeadPitch': -HeadPitch, 'LShoulderPitch': RShoulderPitch, 'RShoulderPitch': LShoulderPitch,
                                        'LElbowYaw': -RElbowYaw, 'RElbowYaw': -LElbowYaw, 'HipRoll': -HipRoll, 'HipPitch': HipPitch}
                            else:

                                # print("Not Mirrored")
                                angles = {'LShoulderRoll': LShoulderRoll, 'LElbowRoll': LElbowRoll,
                                        'RShoulderRoll': RShoulderRoll, 'RElbowRoll': RElbowRoll, 'HeadYaw': HeadYaw,
                                        'HeadPitch': HeadPitch, 'LShoulderPitch': LShoulderPitch, 'RShoulderPitch': RShoulderPitch,
                                        'LElbowYaw': LElbowYaw, 'RElbowYaw': RElbowYaw, 'HipRoll': HipRoll, 'HipPitch': HipPitch}
                            try:
                                if standby is False:
                                    conn.sendall(json.dumps(angles).encode())
                                    cap_msg = str(int((cd_time - (cd_current - cd_start))))
                                else:
                                    conn.sendall(json.dumps("NA").encode())
                                    cap_msg = str(int((cd_time - (cd_current - cd_start))))            
                            except BrokenPipeError:
                                pose.close()
                                cap.release()

                                server.shutdown(socket.SHUT_RDWR)
                                server.close()
                                print("\nClosed Server")
                                return

                            if ((cd_current - cd_start) >= cd_time) and (standby is True):
                                standby = False
                                init_step = False
                                cd_current = time.time()
                                cd_start = time.time()
                            elif ((cd_current - cd_start) >= cd_time) and (standby is False):
                                standby = True
                                init_step = True
                                cd_current = time.time()
                                cd_start = time.time()
        except StopIteration:
            list_iter = iter(args.names)
            continue
        except KeyboardInterrupt:
            break
            # pass

    # Close MediaPipe Pose
    pose.close()
    cap.release()

    server.shutdown(socket.SHUT_RDWR)
    server.close()
    print("\nClosed Server")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--names', nargs='+', default="NA",
                        help='Path to video (Leave blank to use webcam).')
    parser.add_argument("--cam_index", type=int, default=0,
                        help="Index for camera")
    parser.add_argument("--ip", type=str, default="localhost",
                        help="Python 2.7 process IP. Leave default for localhost")
    parser.add_argument("--port", type=int, default=4445,
                        help="Python 2.7 process port number. Leave default for 4445")

    args = parser.parse_args()
    main(args)
