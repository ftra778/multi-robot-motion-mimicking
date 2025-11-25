import argparse
import sys
import os
import qi
import naoqi

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--ip", type=str, default="192.168.0.100",
                        help="Robot IP address. On robot or Local Naoqi: use '127.0.0.1'.")
    parser.add_argument("--port", type=int, default=9559,
                        help="Naoqi port number")
    parser.add_argument("--position", type=str, default="Crouch",
                        help="Robot goto posture.")
    parser.add_argument("--stiffness", type=float, default=0.8,
                        help="Motor stiffness.")
    

    args = parser.parse_args()
    session = qi.Session()
    
    try:
        session.connect("tcp://" + args.ip + ":" + str(args.port))
    except RuntimeError:
        print ("Can't connect to Naoqi at ip \"" + args.ip + "\" on port " + str(args.port) +".\n"
               "Please check your script arguments. Run with -h option for help.")
        sys.exit(1)
        
    # store = session.service("ALStore")
    # print(store.status())

    # tab = session.service("ALTabletService")
    # ALTabletService.cleanWebview()
    battery_service = session.service("ALBattery")
    print(str(battery_service.getBatteryCharge()) + "%")

    posture_service = session.service("ALRobotPosture")  
    motion_service = session.service("ALMotion")  
    life_service = session.service("ALAutonomousLife")
    tracker_service = session.service("ALTracker")
    try:
        life_service.setAutonomousAbilityEnabled("BasicAwareness", False)
        life_service.setAutonomousAbilityEnabled("BackgroundMovement", False)
        life_service.stopAll()
    except AttributeError:
        pass

    tracker_service.stopTracker()
    tracker_service.unregisterAllTargets()

    posture_service.goToPosture(args.position, 0.6)
    motion_service.setStiffnesses("Body", args.stiffness)
    posture_service.stopMove()