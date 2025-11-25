import qi
import naoqi
import argparse
import sys
import random
import math
import json
import csv
import time
import os
import pandas as pd
import numpy as np
import threading
import socket
import json

buf = 0
alive = True
silbot_connected = False

def shut_down(sock):
    sock.shutdown(socket.SHUT_RDWR)
    sock.close()
    print("\nClosed Socket")

# Python 3 process listener
def listener(args):
    global buf
    HOST = args.ip
    PORT = args.port
    client = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    client.connect((HOST,PORT))
    print("Connected to " + HOST + " at port " + str(PORT))
    
    while alive:
        temp_buf = client.recv(1024)
        try:
            if not temp_buf or json.loads(temp_buf) == "NA":
                continue
            buf = temp_buf
        except ValueError:
            print("ValueError: {}".format(buf))
            continue
    shut_down(client)
    return


def main(session):
    global buf
    if session is not None:
        if threading.current_thread().name == "silbot":
            try:
                while alive:
                    session.sendall(json.dumps(buf).encode())
                    session.recv(1024)
                    session.sendall(json.dumps("EOL").encode())
                    session.recv(1024)
                    time.sleep(0.1)
            except KeyboardInterrupt:
                pass
        else:
            max_rt_s = 30
            motion_service = session.service("ALMotion")
            posture_service = session.service("ALRobotPosture")

            names =   [
                                "LShoulderRoll", "LElbowRoll",
                                "RShoulderRoll", "RElbowRoll",
                                "HeadYaw", "HeadPitch",
                                "LShoulderPitch", "RShoulderPitch",
                                "LElbowYaw", "RElbowYaw", "HipRoll", "HipPitch"
                            ]

            if threading.current_thread().getName() is "pepper":
                motion_service.setStiffnesses(names, 0.8)
            if threading.current_thread().getName() in ("nao", "blueberry", "apple"):
                motion_service.setStiffnesses(names[:9], 0.8)
                motion_service.wbEnable(True)
                motion_service.wbFootState("Fixed", "Legs")
                motion_service.wbEnableBalanceConstraint(True, "Legs")
            
            while alive:
                try:
                    joints = json.loads(buf)
                except TypeError:
                    continue

                if threading.current_thread().getName() is "pepper":
                    angles = [val for label, val in zip(joints, joints.values())]
                    joint_strings = [label for label, val in zip(joints, joints.values())]
                    motion_service.setAngles(joint_strings, angles, 0.2)
                if threading.current_thread().getName() in ("nao", "blueberry", "apple"):
                    angles = [val for label, val in zip(joints, joints.values()) if "HipRoll" != label and "HipPitch" != label]
                    joint_strings = [label for label, val in zip(joints, joints.values()) if "HipRoll" != label and "HipPitch" != label]
                    motion_service.setAngles(joint_strings, angles, 0.2)

            
            posture_service.goToPosture("Stand", 0.6)
            motion_service.setStiffnesses("Body", 0.6)
            posture_service.stopMove()
    return


def run_p(args):
    if args.pepper_ip is not "NA":
        session = qi.Session()
        try:
            session.connect("tcp://" + args.pepper_ip + ":" + str(args.pepper_port))
        except RuntimeError:
            print ("Can't connect to Naoqi at ip \"" + args.pepper_ip + "\" on port " + str(args.pepper_port) +".\n"
                "Please check your script arguments. Run with -h option for help.")
            sys.exit(1)
        print("Connected to Pepper\n")
        main(session)
        return

def run_n(args):
    if args.nao_ip is not "NA":
        session = qi.Session()
        try:
            session.connect("tcp://" + args.nao_ip + ":" + str(args.nao_port))
        except RuntimeError:
            print ("Can't connect to Naoqi at ip \"" + args.nao_ip + "\" on port " + str(args.nao_port) +".\n"
                "Please check your script arguments. Run with -h option for help.")
            sys.exit(1)
        print("Connected to NAO\n")
        main(session)
        return

def run_s(args):
    global silbot_connected
    client = None
    try:
        if args.silbot_ip is not "NA":
            global buf
            HOST = args.silbot_ip
            PORT = args.silbot_port
            client = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            client.connect((HOST,PORT))
            print("Connected to SILBOT\n")
            silbot_connected = True
    except KeyboardInterrupt:
        pass
    
    main(client)
    return

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--pepper_ip", type=str, default="NA",
                        help="Robot IP address. On robot or Local Naoqi: use '127.0.0.1'.")
    parser.add_argument("--pepper_port", type=int, default=9559,
                        help="Naoqi port number")
    
    parser.add_argument("--nao_ip", type=str, default="NA",
                        help="Robot IP address. On robot or Local Naoqi: use '127.0.0.1'.")
    parser.add_argument("--nao_port", type=int, default=9559,
                        help="Naoqi port number")
    
    parser.add_argument("--silbot_ip", type=str, default="NA",
                        help="Robot IP address. On robot or Local Naoqi: use '127.0.0.1'.")
    parser.add_argument("--silbot_port", type=int, default=6555,
                        help="Naoqi port number")
    
    parser.add_argument("--ip", type=str, default="localhost",
                        help="Pose capture process IP. Leave default for localhost")
    parser.add_argument("--port", type=int, default=4445,
                        help="Pose capture process port number. Leave default for 4445")

    args = parser.parse_args()
    

    pepper_thread = threading.Thread(target=run_p, name="pepper", args=(args,))
    nao_thread = threading.Thread(target=run_n, name="nao", args=(args,))
    silbot_thread = threading.Thread(target=run_s, name="silbot", args=(args,))
    listener_thread = threading.Thread(target=listener, name="listener", args=(args,))

    pepper_thread.start()
    nao_thread.start()
    silbot_thread.start()
    listener_thread.start()

    while alive:
        try:
            time.sleep(.1)
        except KeyboardInterrupt:
            alive = False
            if args.silbot_ip is not "NA" and silbot_connected is False:
                HOST = args.silbot_ip
                PORT = args.silbot_port
                client = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                client.connect((HOST,PORT))
                shut_down(client)
                print("Killed SILBOT connection manually")

    pepper_thread.join()
    nao_thread.join()
    silbot_thread.join()
    listener_thread.join()
