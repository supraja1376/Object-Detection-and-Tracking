# Object Detection and Tracking

A real-time object detection and tracking application developed using Python, YOLOv8, OpenCV, and DeepSORT.

## Project Overview
This project detects multiple objects from a live webcam feed and tracks them using unique tracking IDs. YOLOv8 is used for object detection, while DeepSORT helps maintain object identities across video frames.

## Technologies Used
- Python 3.12
- OpenCV
- YOLOv8
- DeepSORT
- PyTorch

## Features
- Real-time webcam video input
- Object detection using YOLOv8
- Object tracking using DeepSORT
- Bounding boxes around detected objects
- Tracking IDs for detected objects

## Installation

Install the required libraries:

```bash
pip install opencv-python ultralytics deep-sort-realtime
```

Install PyTorch CPU version:

```bash
py -3.12 -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cpu
```

## Run the Project

```bash
py -3.12 app.py
```

## Author
Supraja S
