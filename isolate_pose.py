import argparse
import sys
import os
import json
from pathlib import Path

# In case AlphaPose detects more than one person in the video,
# run this script to remove the pose from multiple people

def isolate(gestures, index):
    for gesture in gestures:
        if not os.path.isfile(gesture):
            print(f"{gesture} was not found, skipping...")
            continue
        
        
        with open(gesture, 'r') as f:
            alphapose = json.load(f)

        with open(gesture[:-5] + r"_old.json", 'w', newline='') as f:
            json.dump(alphapose, f, indent=4)
            
        write = []
        id = "-1.jpg"
        index_iter = -1
        for step in alphapose:
            if id != step["image_id"]:
                index_iter = -1
                id = step["image_id"]

            index_iter = index_iter + 1
            if index_iter != index:
                continue

            write.append(step)

        
        with open(gesture, 'w', newline='') as f:
            # w = json.writer(f, delimiter=',', quotechar='"', quoting=csv.QUOTE_MINIMAL)
            json.dump(write, f, indent=4)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--names", nargs='*',
                        help="Name of gesture(s)")
    parser.add_argument("--index", type=int, default=0,
                        help="Index of pose to isolate")
    args = parser.parse_args()
    print(args.names)

    isolate(args.names, args.index)


