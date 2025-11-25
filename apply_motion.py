import argparse
import sys
import math
import pandas as pd
import os
import qi
import naoqi
import threading
import yaml
from yaml import load
import filters
from pathlib import Path
# from PepperKinematics.inverse_kinematics import get_head_angles, get_arm_all_angles, get_torso_angles
# from MotionBERT import infer_wild

useblf = True           # Enable use of filter to robot movements
usewma = True           # Enable use of filter to robot movements
usemovelim = True

class GestureMimicking():
    def __init__(self, robot="pepper"):
        if robot == "blueberry" or robot == "apple":
            robot = "nao"
        
        with open(".repopath", "r") as f:
            self.projdir = Path(f.read())
        # stream = open(os.path.expanduser("~") + r"/pepper-motion-mimicking/src/config/" + robot + r".yaml", 'r')
        stream = open(str(self.projdir / (r"config/" + robot + r".yaml")), 'r')
        self.conf = yaml.safe_load(stream)
        stream.close()

        self.robot = robot
        self.fil = None
        self.gesture = None
        self.joint_angles = self.conf["joints"]
        self.movement = {}
        self.time = None

        self.names = self.conf["joints"]


    # Read gesture names and filter movements
    def read(self, gesture):        
        # names = self.conf['joints']
        self.gesture = gesture
        self.fil = filters.Filters(motion_name=gesture, joint_information=self.conf["joint_information"], motion_settings=self.conf["motion_settings"])

        if self.robot == 'pepper':
            # df = pd.read_csv(self.projdir / "csv/gestures/{}.csv".format(gesture))
            df = pd.read_csv(gesture)
            columns = list(df.columns.values)
            # labels = [h for h in columns]
            
            JointAngles = [h for h in columns if 'Time' != h and 'LHipRoll' != h and 'RHipRoll' != h and 'LHipPitch' != h and 'RHipPitch' != h and 'LKneePitch' != h and 'RKneePitch' != h]
            self.joint_angles = JointAngles
            self.movement = {}
            for j in JointAngles:
                try:
                    self.movement[j] = df[j].values.tolist()
                except KeyError:
                    continue
            
        elif self.robot == 'nao' or self.robot == 'blueberry' or self.robot == 'apple':
            df = pd.read_csv(os.path.expanduser("~") + r"/pepper-motion-mimicking/csv/gestures/" + gesture + r".csv")
            columns = list(df.columns.values)

            JointAngles = [h for h in columns if 'Time' != h and 'HipRoll' != h and 'HipPitch' != h]

            self.movement = {}
            for j in JointAngles:
                try:
                    self.movement[j] = df[j].values.tolist()
                except KeyError:
                    continue
            
        # Filter data
        for jname in self.movement:
            self.movement[jname] = self.fil.blf(self.movement[jname])

        for jname in self.movement:
            self.movement[jname] = self.fil.wma(self.movement[jname])
        self.time = df['Time'].values.tolist()
        
        # Change speed based on given factor
        for times in range(len(self.time)):
            self.time[times] = self.time[times] / self.conf["speed_factor"]
            
        # Move limiter prevents motors from moving beyond max speeds
        for jname, jstring in self.movement.iteritems():
            self.movement[jname] = self.fil.move_limiter(self.movement[jname], jname, self.time)

        


    def apply(self, useWholeBody, services):   # Move all proxy initializations to master
        if self.robot == "pepper":
            # life_service = session.service("ALAutonomousLife")
            services["life_service"].setAutonomousAbilityEnabled("BasicAwareness", False)
            services["life_service"].setAutonomousAbilityEnabled("BackgroundMovement", False)

        services["tracker_service"].registerTarget("Face", 0.2)

        # Start tracker
        services["tracker_service"].track("Face")
        services["motion_service"].setStiffnesses(self.names, 0.8)

        # Separate data
        self.names = self.joint_angles
        angleLists = [self.movement[self.joint_angles[i]] for i in range(len(self.joint_angles))]
        timeLists = [self.time for j in range(len(self.joint_angles))]
            

        arm_names = self.names[:4] + self.names[6:10]
        arm_angles = angleLists[:4] + angleLists[6:10]
        arm_times = timeLists[:4] + timeLists[6:10]

        head_names = self.names[4:6]
        head_angles = angleLists[4:6]
        head_times = timeLists[4:6]

        if self.robot == 'pepper':
            hip_names = self.names[10:12]
            hip_angles = angleLists[10:12]
            hip_times = timeLists[10:12]
        elif self.robot == 'nao' or self.robot == 'blueberry' or self.robot == 'apple':
            hip_names = self.names[10:16]
            hip_angles = angleLists[10:16]
            hip_times = timeLists[10:16]

            services["motion_service"].wbEnable(True)
            services["motion_service"].wbFootState("Fixed", "Legs")
            services["motion_service"].wbEnableBalanceConstraint(True, "Legs")

        # Perform movement
        if True:        
            # Hand settings based on motion type
            if self.gesture in ('beckon', 'beckonr', 'big-wave', 'big-waver', 'high-five-give', 'high-five-giver', 'high-five-receive', 'high-five-receiver', 'shrug', 'shrugr', 'manual/brush'):
                services["motion_service"].openHand('RHand')
            if self.gesture in ('big-wave', 'shrug', 'wave', 'waver', 'manual/brush'):
                services["motion_service"].openHand('LHand')
            if self.gesture in ('celebrate', 'celebrate2'):
                services["motion_service"].closeHand('RHand')
            if self.gesture in ('celebrate', 'celebrate2'):
                services["motion_service"].closeHand('LHand')
                
            # Slowly move robot joints into position
            try:
                if useWholeBody is True or self.conf["motion_settings"][self.gesture]['name'] == 'whole':
                    services["motion_service"].angleInterpolationWithSpeed(self.names, [i[0] for i in angleLists], 0.2)
                    services["motion_service"].angleInterpolation(self.names, angleLists, timeLists, True)
                elif self.conf["motion_settings"][self.gesture]['name'] == 'upper':
                    services["motion_service"].angleInterpolationWithSpeed(arm_names + hip_names, [i[0] for i in (arm_angles + hip_angles)], 0.2)
                    services["motion_service"].angleInterpolation(arm_names + hip_names, arm_angles + hip_angles, arm_times + hip_times, True)
                elif self.conf["motion_settings"][self.gesture]['name'] == 'arms':
                    services["motion_service"].angleInterpolationWithSpeed(arm_names, [i[0] for i in arm_angles], 0.2)
                    services["motion_service"].angleInterpolation(arm_names, arm_angles, arm_times, True)
                elif self.conf["motion_settings"][self.gesture]['name'] == 'head':
                    services["motion_service"].angleInterpolationWithSpeed(head_names, [i[0] for i in head_angles], 0.2)
                    services["motion_service"].angleInterpolation(head_names, head_angles, head_times, True)
                elif self.conf["motion_settings"][self.gesture]['name'] == 'hips':
                    services["motion_service"].angleInterpolationWithSpeed(hip_names, [i[0] for i in hip_angles], 0.2)
                    services["motion_service"].angleInterpolation(hip_names, hip_angles, hip_times , True)
            except KeyError:
                    services["motion_service"].angleInterpolationWithSpeed(self.names, [i[0] for i in angleLists], 0.2)
                    services["motion_service"].angleInterpolation(self.names, angleLists, timeLists, True)
                    
    def run(self, gesture, useWholeBody, services):
        services["posture_service"].goToPosture("Stand", 0.6)
        self.read(gesture)
        self.apply(useWholeBody, services)
        services["posture_service"].goToPosture("Stand", 0.6)
    
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--robot", type=str, default="pepper",
                        help="Robot name. Leave blank for pepper")
    parser.add_argument("--ip", type=str, default="localhost",
                        help="Robot IP address. Default is localhost")
    parser.add_argument("--port", type=int, default=9559,
                        help="Naoqi port number. Default is 9559")
    parser.add_argument("--name", type=str, default=r"beckon",
                        help="Name of gesture")
    parser.add_argument("--whole_body", type=bool, default=False,
                        help="Uses the whole body in the motion")

    args = parser.parse_args()
    if args.robot is not "dummy":
        session = qi.Session()
        try:
            session.connect("tcp://" + args.ip + ":" + str(args.port))
        except RuntimeError:
            print ("Can't connect to Naoqi at ip \"" + args.ip + "\" on port " + str(args.port) +".\n"
                "Please check your script arguments. Run with -h option for help.")
            sys.exit(1)
        print("Connected to " + args.robot + "\n")
        
    # Movement services
    motion_service = session.service("ALMotion")
    posture_service = session.service("ALRobotPosture")
    life_service = session.service("ALAutonomousLife")
    tracker_service = session.service("ALTracker")

    services = {    
                    "motion_service": motion_service,
                    "posture_service": posture_service,
                    "life_service": life_service,
                    "tracker_service": tracker_service
                }
        
    gm = GestureMimicking(args.robot)

    gm.run(args.name, args.whole_body, services)

    
    