import random
import math
import json
import csv
import time
import os

class MyClass(GeneratedClass):
    def __init__(self):
        GeneratedClass.__init__(self)
        self.motion_service = ALProxy('ALMotion')
        self.posture_service = ALProxy('ALRobotPosture')
        self.tracker_service = ALProxy("ALTracker")
        self.tts = ALProxy('ALTextToSpeech')
        self.names =   [
                            "LShoulderRoll", "LElbowRoll",
                            "RShoulderRoll", "RElbowRoll",
                            "HeadYaw", "HeadPitch",
                            "LShoulderPitch", "RShoulderPitch",
                            "LElbowYaw", "RElbowYaw",
                            "HipRoll", "LHipPitch",
                            "LHipRoll", "LHipPitch",
                            "RHipRoll", "RHipPitch"
                        ]
        self.angles = [[], [], [], [], [], [], [], [], [], [], [], []]
        self.times = []
        self.gesture = r"bow"


    def onLoad(self):
        #put initialization code here
        pass

    def onUnload(self):
        #put clean-up code here
        pass

    def onInput_onStart(self):
        # TERMS:
        #        - Roll: Rotation around x axis
        #        - Pitch: Rotation around y axis
        #        - Yaw: Rotation around z axis


        ## USER PARAMETERS
        # Bilateral Filter Parameters
        epsilon = 1e-6          # Value close to zero to avoid special cases with math functions
        k = 3                   # Value range
        sigma_t = 1.0           # Neighbouring value influence (Higher value = other values have higher influence)
        sigma_g = 1.5           # Value similarity influence (Higher value = other values with higher difference have higher influence)
        useblf = True           # Enable use of filter to robot movements

        # Weighted Moving Average Parameters
        commonWeights = [1, 2, 4]
        usewma = True           # Enable use of filter to robot movements

        # Move Limiter Parameters
        usemovelim = True

        # Other Parameters
        speed_factor = 0.4     # Change speed of motion (Higher value -> Faster movements, Lower value -> Slower movements)
        move = True            # Execute motion
        isAbsolute = True      # Use absolute angle references

        # Track faces for motions that don't require the head
        targetName = "Face"
        faceWidth = 0.2

        # Settings for motions: {'Name' : ['Body Area', 'WMA Weights']}
        useWholeBody = False
        motion_settings = {
                            'beckon': ['upper', commonWeights],
                            'big-wave': ['arms', commonWeights],
                            'bow' : ['hips', commonWeights],
                            'celebrate' : ['arms', commonWeights],
                            'head-shake' : ['head', commonWeights],
                            'high-five-give' : ['arms', commonWeights],
                            'high-five-receive' : ['arms', commonWeights],
                            'shrug' : ['arms', commonWeights],
                            'wave' : ['arms', list(range(0, 8, 1))],
                            'beckonr': ['upper', commonWeights],
                            'big-waver': ['arms', commonWeights],
                            'bowr' : ['hips', commonWeights],
                            'celebrater' : ['arms', commonWeights],
                            'head-shaker' : ['head', commonWeights],
                            'high-five-giver' : ['arms', commonWeights],
                            'high-five-receiver' : ['arms', commonWeights],
                            'shrugr' : ['arms', commonWeights],
                            'waver' : ['arms', commonWeights],
                            'test' : ['arms', commonWeights]
                           }

        # Joint information: {'name': [Max Speed, Lowest Angle Value, Highest Angle Value]}
        joint_information = {
                            'LShoulderRoll': [7.0, 0.0085, 1.56],
                            'LElbowRoll': [9.0, -1.56, -0.0085],
                            'RShoulderRoll': [9.0, -1.56, -0.0085],
                            'RElbowRoll': [9.0, 0.0085, 1.56],
                            'HeadYaw': [7.0, -2.06, 2.06],
                            'HeadPitch': [9.0, -0.704, 0.443],
                            'LShoulderPitch': [7.0, -2.083, 2.083],
                            'RShoulderPitch': [7.0, -2.083, 2.083],
                            'LElbowYaw': [7.0, -2.083, 2.083],
                            'RElbowYaw': [7.0,-2.083, 2.083],
                            'HipRoll': [2.0, -0.512, 0.512],
                            'HipPitch': [2.5, -0.101, 0.101],
                            'LHipRoll': [2.0, 0.0, 0.731],
                            'LHipPitch': [2.5, -0.101, 0.101],
                            'RHipRoll': [2.0, 0.0, 0.731],
                            'RHipPitch': [2.5, -0.101, 0.101]
                            }

        # Bilateral Rotational Filter
        def compute_w(T):
            n = len(T)
            w = [0] * n
            for i in range(n - 1):
                if abs(T[i]) < epsilon:
                    w[i] = math.log(abs(T[i + 1]) + epsilon)
                else:
                    w[i] = math.log(abs(T[i] ** -1 * T[i + 1]) + epsilon)
            return w

        def normalize(m_values):
            return [m / sum(m_values) for m in m_values]

        def euclidean_distance(n, m):
            return abs(n-m)

        def bof(T):
            n = len(T)
            k_range = range(-k, k + 1)

            w_values = compute_w(T)
            T_bar = [0] * n

            for i in range(n):
                m_values = [0] * len(k_range)
                b_values = [0] * len(k_range)

                for j, r in enumerate(k_range):
                    spacial_difference = math.exp(-abs(r) / (2 * sigma_t ** 2))
                    intensity_difference = math.exp(-euclidean_distance(i, i + r) / (2 * sigma_g ** 2))
                    m_values[j] = spacial_difference * intensity_difference
                m_values = normalize(m_values)

                for j, r in enumerate(k_range):
                    if -k <= r < 0:
                        b_values[j] = sum(m_values[j] for j in range(-k, r))
                    elif 0 <= r < k:
                        b_values[j] = sum(m_values[j] for j in range(r + 1, k + 1))

                T_bar[i] = T[i] * math.exp(sum(b * w for b, w in zip(b_values, w_values[i - k: i + k + 1])))

            return T_bar

        # Weighted Moving Average filter
        def wma(data, weights=None):
            if weights is None:
                weights = list(range(1, 3))

            temp_data = [0 for _ in range(data.__len__() - (weights.__len__() - 1))]
            divisor = 0

            for i in range(0, weights.__len__()):
                divisor = divisor + weights[i]

            for i in range(weights.__len__() - 1, data.__len__()):
                quotient = 0
                for j in range(i-(weights.__len__()-1), i+1):
                    quotient = quotient + (data[j] * weights[j + (weights.__len__()-1)-i])
                temp_data[i - weights.__len__()+1] = quotient/divisor

            data[weights.__len__()-1:] = temp_data

            return data

        # Limit the movement and speed of movements
        def move_limiter(in_data, name, time):
            data = in_data[:]
            for i in range(1, len(data)):
                # If joint is moving too fast, reassign angles by an acceptable amount
                if (data[i] - data[i-1])/(time[i] - time[i-1]) > (joint_information[name][0]):
                    data[i] = data[i-1] + ((time[i] - time[i-1]) * (joint_information[name][0]))
                elif (data[i] - data[i-1])/(time[i] - time[i-1]) < -(joint_information[name][0]):
                    data[i] = data[i-1] - ((time[i] - time[i-1]) * (joint_information[name][0]))

                # If joint is outside of range, reassign to min/max range bounds
                if data[i] < joint_information[name][1]:
                    data[i] = joint_information[name][1]
                if data[i] > joint_information[name][2]:
                    data[i] = joint_information[name][2]

            return data

        # Read gesture CSV
        i = 0
        with open((os.path.expanduser("~") + r"/pepper-motion-mimicking/CSV/Gestures/" + self.gesture + r".csv"), mode ='r') as file:
            #reading the CSV file
            csvFile = csv.reader(file)
            i = 0

            for lines in csvFile:
                if len(lines) != 0:
                    if i != 0:
                        for j in range(lines.__len__()):
                            lines[j] = float(lines[j])
                        for tp in range(0, len(lines) - 1):        # Transpose list
                            self.angles[tp].append(lines[tp+1])
                        self.times.append(lines[0] / speed_factor)

                    else:
                        i= i + 1

        # Filter data
        if useblf is True:
            for jname in range(len(self.angles)):
                self.angles[jname] = bof(self.angles[jname])

        if usewma is True:
            for jname in range(len(self.angles)):
                self.angles[jname] = wma(self.angles[jname], motion_settings[self.gesture][1])

        # Move limiter prevents motors from moving beyond max speeds
        if usemovelim is True:
            for jname, jstring in zip(range(len(self.angles)), ['LShoulderRoll', 'LElbowRoll', 'RShoulderRoll', 'RElbowRoll', 'HeadYaw', 'HeadPitch', 'LShoulderPitch', 'RShoulderPitch', 'LElbowYaw', 'RElbowYaw', 'HipRoll', 'HipPitch']):
                self.angles[jname] = move_limiter(self.angles[jname], jstring, self.times)

        # Split "HipRoll" into left and right sides
        RHipRoll = []
        LHipRoll = []
        for hr in self.angles[10]:
            if hr <= 0:
                RHipRoll.append(hr)
                LHipRoll.append(0)
            if hr >= 0:
                RHipRoll.append(0)
                LHipRoll.append(hr)
        
        self.angles[10] = LHipRoll
        self.angles.append(RHipRoll)
        self.angles.append(self.angles[11])

        timeLists = [self.times for _ in range(len(self.angles))]

        self.posture_service.goToPosture('StandInit', 0.5)
        self.motion_service.wbEnable(True)
        self.motion_service.wbFootState("Fixed", "Legs")
        self.motion_service.wbEnableBalanceConstraint(True, "Legs")
        self.motion_service.setStiffnesses((self.names[:10] + self.names[12:]), 0.1)

        # Perform movement
        if move is True:

            # Hand settings based on motion type
            if self.gesture in ('beckon', 'beckonr', 'big-wave', 'big-waver', 'high-five-give', 'high-five-giver', 'high-five-receive', 'high-five-receiver', 'shrug', 'shrugr'):
                self.motion_service.openHand('RHand')
                self.motion_service.openHand('LHand')
            if self.gesture in ('big-wave', 'shrug', 'wave', 'waver'):
                self.motion_service.openHand('LHand')
            if self.gesture in (['celebrate']):
                self.motion_service.closeHand('RHand')
            if self.gesture in (['celebrate']):
                self.motion_service.closeHand('LHand')

            # Slowly move robot joints into position
            self.motion_service.angleInterpolationWithSpeed((self.names[:10] + self.names[12:]), [i[0] for i in self.angles], 0.2)
            self.tts.say(str(len((self.names[:10] + self.names[12:]))))

            if useWholeBody is False:
                self.motion_service.angleInterpolation((self.names[:10] + self.names[12:]), self.angles, timeLists, isAbsolute)
            elif motion_settings[self.gesture][0] is 'upper':
                self.motion_service.angleInterpolation((self.names[:4] + self.names[6:10]), (self.angles[:4] + self.angles[6:10]), (timeLists[:4] + timeLists[6:10]), isAbsolute)
            elif motion_settings[self.gesture][0] is 'arms':
                self.motion_service.angleInterpolation((self.names[:4] + self.names[6:10]), (self.angles[:4] + self.angles[6:10]), (timeLists[:4] + timeLists[6:10]), isAbsolute)
            elif motion_settings[self.gesture][0] is 'head':
                self.motion_service.angleInterpolation(self.names[4:6], self.angles[4:6], timeLists[4:6], isAbsolute)
            elif motion_settings[self.gesture][0] is 'hips':
                self.motion_service.angleInterpolation(self.names[12:], self.angles[11:], timeLists[11:] , isAbsolute)
            self.posture_service.goToPosture('StandInit', 0.5)

        # Stop tracker
        self.tracker_service.stopTracker()
        self.tracker_service.unregisterAllTargets()
        self.motion_service.setStiffnesses(self.names[:10], 0.0)
        self.motion_service.wbEnable(False)

        self.onStopped() #activate the output of the box

    pass

    def onInput_onStop(self):
        self.onUnload() #it is recommended to reuse the clean-up as the box is stopped
        self.onStopped() #activate the output of the box