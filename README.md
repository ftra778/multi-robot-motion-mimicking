This is a step-by-step guide to running the multi-robot motion mimicking software. This is currently in the beta phase, therefore it is still under development. Features are still being developed for this system. Any feedback would be appreciated.

# SECTION 0: SETUP
## Step 0: Prerequisites
### Python environments
I would highly recommend using [conda](https://www.anaconda.com/docs/getting-started/miniconda/install) to manage separate Python environments as there are three different environments used in this guide

### MediaPipe
To install [MediaPipe](https://ai.google.dev/edge/mediapipe/solutions/setup_python), you can install by running the following command with a Python version 3.9-3.12
```
python -m pip install mediapipe
```
### AlphaPose
To install [AlphaPose](https://github.com/MVIG-SJTU/AlphaPose/), you can follow [this guide](https://github.com/MVIG-SJTU/AlphaPose/blob/master/docs/INSTALL.md) with a Python version 3.7+ (I use Python 3.8.15). Be careful with CUDA and NVIDIA driver versions, it can be very tricky to set up correctly.

### MotionBERT
To install [MotionBERT](https://github.com/Walter0807/MotionBERT), you must also install AlphaPose. You can follow [this guide](https://github.com/Walter0807/MotionBERT/blob/main/README.md) with a Python version 3.7+ (I use the same version as the AlphaPose step)

### Multi-Robot Motion Mimicking
To install, please extract the multi-robot-motion-mimicking.zip file, preferrably to home (If you're reading this, you've most likely already done so). To initialize the paths, run the init.py file in Python 3+ by running
```
python init.py
```

# SECTION 1: RECORDED VIDEOS
## Step 1: Motion Capture
### AlphaPose
To capture the motion from the AlphaPose model, you need to follow these steps in the Python 3.7+ environment:

```
cd ~/AlphaPose
python scripts/demo_inference.py --cfg ${cfg_file} --checkpoint ${trained_model} --video {video_path} --outdir {json_path} --save_video
```

e.g:

```
python scripts/demo_inference.py --cfg ~/AlphaPose/configs/halpe_26/resnet/256x192_res50_lr1e-3_2x.yaml --checkpoint ~/AlphaPose/pretrained_models/halpe26_fast_res50_256x192.pth --video ~/multi-robot-motion-mimicking/videos/pose-videos/wave.mp4 --outdir ~/multi-robot-motion-mimicking/csv/gestures/alphapose/ --save_video
```

From here I highly recommend manually renaming the `alphapose-result.json` file to the name of the gesture so that it is not overwritten later and for better general organization. The file should be saved in the `.../csv/gestures/alphapose/` directory as a “.json” file

I also recommend checking the video output (in the same directory stated in the `--outdir` flag) to make sure that no other pose was captured. In case there were more than one person in the video that had their pose captured, run the following file with the following parameters:

```
python isolate_pose.py --name ${json_path} --index ${person_id}
```

e.g:
```
python isolate_pose.py --name ~/multi-robot-motion-mimicking/csv/gestures/alphapose/wave.json --index 0
```

Unfortunately, there is currently no way to link the ID of a pose captured to a person in the alphapose video output, so you will need to guess the ID.

### MotionBERT
To capture the motion from the MotionBERT model, you will need to follow both the steps above in the **AlphaPose** section, as well as the following steps:

```
cd ~/MotionBERT
python infer_wild.py --vid_path ${video_path} --json_path ${alphapose_json_path} --out_path ${output_path}
```

e.g:

```
python infer_wild.py --vid_path ~/multi-robot-motion-mimicking/videos/pose-videos/wave.mp4 --json_path ~/multi-robot-motion-mimicking/csv/gestures/alphapose/wave.json --out_path ~/multi-robot-motion-mimicking/csv/gestures/motionbert/
```

Same as AlphaPose, I highly recommend renaming the output files to prevent file overriding. The file should be saved in the `csv/gestures/motionbert/` directory as a “.npy” file

### MediaPipe
MediaPipe is run in step 2


## Step 2: Translate Motions
Once you capture the motions, you need to convert the joint coordinates into localised angles using the pose_capture.py script in the Python 3.10 environment:

```
cd ~/multi-robot-motion-mimicking
```

### AlphaPose
```
python pose_capture.py --name ${json_path}--video ${video_path} --model alphapose --write
```

e.g:
```
python pose_capture.py --name ~/multi-robot-motion-mimicking/csv/gestures/alphapose/wave.json --video ~/multi-robot-motion-mimicking/videos/pose-videos/wave.mp4 --model alphapose --write
```

### MotionBERT
```
python pose_capture.py --name ${npy_path} --video {video_path} --model motionbert --write
```

e.g:
```
python pose_capture.py --name ~/multi-robot-motion-mimicking/csv/gestures/motionbert/wave.npy --video ~/multi-robot-motion-mimicking/videos/pose-videos/wave.mp4 --model motionbert --write
```

### MediaPipe
```
python pose_capture.py --name ${video_path} --model mediapipe --write
```

e.g:
```
python pose_capture.py --name ~/multi-robot-motion-mimicking/videos/pose-videos/wave.mp4 --model mediapipe --write
```


## Step 3: Apply Motions
In the Python 2.7 environment, you can run:

```
python apply_motion.py --name ${csv_path} --ip ${pepper_ip} --port ${pepper_port}
```

e.g:
### AlphaPose
```
python apply_motion.py --name ~/multi-robot-motion-mimicking/csv/gestures/alphapose/wave.csv --ip 192.168.0.3 --port 9559
```

### MotionBERT
```
python apply_motion.py --name ~/multi-robot-motion-mimicking/csv/gestures/motionbert/wave.csv --ip 192.168.0.3 --port 9559
```

### MediaPipe
```
python apply_motion.py --name ~/multi-robot-motion-mimicking/csv/gestures/mediapipe/wave.csv --ip 192.168.0.3 --port 9559
```


# SECTION 2: REALTIME
Unfortunately, only MediaPipe can be used for realtime motion mimicking. This can be run in either camera or video mode by changing the “names” argument. The videos mode supports multiple videos. This system also supports multiple robots i.e: Pepper and NAO.

When running both programs, the camera/video wont start until both processes are running and connected to each other. To begin applying the motions, raise your hands into the two red circles for three seconds and to stop applying the motions, lower your hands into the two red circles for three seconds.

## Step 1: Translate + Capture

In the Python 3.10 environment run:

```
python pose_realtime --ip ${python2.7-process-ip} --port ${python2.7-process-port} --name ${video_path} --cam_index ${camera_index}
```

e.g:
Using Camera
```
python pose_realtime.py
```

Using Video(s)
```
python pose_realtime.py --names ~/multi-robot-motion-mimicking/videos/pose-videos/wave.mp4 ~/multi-robot-motion-mimicking/videos/pose-videos/bow.mp4
```

## Step 2: Apply Motion
In the Python 2.7 environment run:

```
python apply_realtime.py --ip ${python3.10-process-ip} --port ${python3.10-process-port} --pepper_ip ${pepper_ip} --pepper_port ${pepper_port} --nao_ip ${nao_ip} --nao_port ${nao_port}
```

e.g:
```
python apply_realtime.py --pepper_ip 192.168.0.3 --pepper_port 9559
```