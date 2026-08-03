import os
import sys

# Force FFmpeg to use TCP for RTSP instead of UDP, which is far more
# resilient to packet loss/reordering on home networks. Must be set
# before OpenCV opens any capture.
os.environ.setdefault('OPENCV_FFMPEG_CAPTURE_OPTIONS', 'rtsp_transport;tcp')

import cv2
import numpy as np
import math
import time
import torch

# Disable MKLDNN to prevent PyTorch from crashing on older CPUs
torch.backends.mkldnn.enabled = False

from ultralytics import YOLO

# --- 1. SET UP THE PERSPECTIVE MATRIX ---
# Calibrated against the 704x480 driveway zone (top edge = far/near garage,
# bottom edge = near/close to camera; cars travel vertically in frame here).
# Points are ordered clockwise (TL, TR, BR, BL) so the debug overlay draws a
# proper rectangle instead of crossed diagonals.
pts_source = np.float32([[262, 88], [370, 88], [370, 158], [262, 158]])
scale = 10
distance_feet = 25
width_pixels = distance_feet * scale
height_pixels = 150
pts_target = np.float32([[0, 0], [0, height_pixels], [width_pixels, height_pixels], [width_pixels, 0]])
matrix = cv2.getPerspectiveTransform(pts_source, pts_target)

# --- 2. INITIALIZE YOLO TRACKER (This is the line that was missing!) ---
print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] Loading YOLO model...")
model = YOLO('yolov8n.pt')
print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] Model loaded.")

# --- 3. VIDEO PROCESSING SETUP ---
rtsp_url = os.environ.get('RTSP_URL')
if not rtsp_url:
    sys.exit("RTSP_URL environment variable is not set.")

def connect(url):
    safe_url = url.split('@', 1)[-1]
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] Connecting to rtsp://***:***@{safe_url}...")
    capture = cv2.VideoCapture(url)
    capture.set(cv2.CAP_PROP_BUFFERSIZE, 2)
    if capture.isOpened():
        print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] Connected to stream.")
    else:
        print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] Failed to open stream.")
    return capture

cap = connect(rtsp_url)

vehicle_data = {}
MOTION_THRESHOLD_PIXELS = 15
MIN_TRAVEL_FRACTION = 0.8

# --- 4. DEBUG SNAPSHOTS ---
# Periodically write the latest frame (with detection boxes and the
# calibrated measurement zone overlaid) so it can be inspected from
# outside the container without a display.
SNAPSHOT_DIR = os.environ.get('SNAPSHOT_DIR', '/app/debug')
SNAPSHOT_INTERVAL_SECONDS = float(os.environ.get('SNAPSHOT_INTERVAL_SECONDS', 5))
os.makedirs(SNAPSHOT_DIR, exist_ok=True)
last_snapshot_time = 0

while True:
    if not cap.isOpened():
        print("Stream not open. Retrying in 5s...")
        time.sleep(5)
        cap = connect(rtsp_url)
        continue

    ret, frame = cap.read()
    if not ret:
        print("Stream disconnected. Attempting to reconnect...")
        cap.release()
        time.sleep(5)
        cap = connect(rtsp_url)
        continue
    
    # Run YOLO tracking
    results = model.track(frame, persist=True, classes=[2, 3, 5, 7], verbose=False)

    now = time.time()
    if now - last_snapshot_time >= SNAPSHOT_INTERVAL_SECONDS:
        last_snapshot_time = now
        frame_h, frame_w = frame.shape[:2]
        annotated = results[0].plot()

        # Draw the calibrated measurement zone (pts_source) in red so it's
        # easy to see whether it still lines up with the road in frame.
        cv2.polylines(annotated, [pts_source.astype(np.int32)], isClosed=True, color=(0, 0, 255), thickness=2)

        # Draw a labeled grid so pixel coordinates can be read directly off
        # the image for recalibrating pts_source.
        grid_step = 100
        for gx in range(0, frame_w, grid_step):
            cv2.line(annotated, (gx, 0), (gx, frame_h), (0, 255, 255), 1)
            cv2.putText(annotated, str(gx), (gx + 2, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)
        for gy in range(0, frame_h, grid_step):
            cv2.line(annotated, (0, gy), (frame_w, gy), (0, 255, 255), 1)
            cv2.putText(annotated, str(gy), (2, gy + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)

        cv2.putText(annotated, f"{frame_w}x{frame_h}", (frame_w - 150, frame_h - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

        detection_count = 0 if results[0].boxes.id is None else len(results[0].boxes.id)
        cv2.imwrite(os.path.join(SNAPSHOT_DIR, 'latest.jpg'), annotated)
        print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] Snapshot saved ({frame_w}x{frame_h}). Tracked objects this frame: {detection_count}")

    if results[0].boxes.id is not None:
        boxes = results[0].boxes.xyxy.cpu().numpy()
        track_ids = results[0].boxes.id.int().cpu().numpy()

        for box, track_id in zip(boxes, track_ids):
            x1, y1, x2, y2 = box
            
            # Find the bottom center of the bounding box
            bottom_center_x = (x1 + x2) / 2
            bottom_center_y = y2
            
            if track_id not in vehicle_data:
                vehicle_data[track_id] = {
                    'raw_entry_x': bottom_center_x,
                    'raw_entry_y': bottom_center_y,
                    'is_moving': False,
                    'entry_time': None, 
                    'entry_x_transformed': None,
                    'latest_time': None, 
                    'latest_x_transformed': None,
                    'speed_calculated': False
                }
            
            data = vehicle_data[track_id]
            
            # Filter out parked cars
            if not data['is_moving']:
                distance_moved = math.sqrt((bottom_center_x - data['raw_entry_x'])**2 + (bottom_center_y - data['raw_entry_y'])**2)
                if distance_moved > MOTION_THRESHOLD_PIXELS:
                    data['is_moving'] = True
                else:
                    continue 
                    
            if data['is_moving']:
                point = np.array([[[bottom_center_x, bottom_center_y]]], dtype=np.float32)
                transformed_point = cv2.perspectiveTransform(point, matrix)
                tx, ty = transformed_point[0][0]
                
                current_time = time.time() 
                
                # Check if it is inside the measurement zone
                if 0 <= tx <= width_pixels and 0 <= ty <= height_pixels:
                    if data['entry_time'] is None:
                        data['entry_time'] = current_time
                        data['entry_x_transformed'] = tx
                        data['latest_time'] = current_time
                        data['latest_x_transformed'] = tx
                    else:
                        data['latest_time'] = current_time
                        data['latest_x_transformed'] = tx
                
                # Calculate Speed
                if data['entry_time'] is not None and not data['speed_calculated']:
                    distance_covered_pixels = abs(data['latest_x_transformed'] - data['entry_x_transformed'])
                    
                    if distance_covered_pixels >= MIN_TRAVEL_FRACTION * width_pixels:
                        distance_covered_feet = distance_covered_pixels / scale
                        time_seconds = data['latest_time'] - data['entry_time'] 
                        
                        if time_seconds > 0:
                            speed_fps = distance_covered_feet / time_seconds
                            speed_mph = speed_fps * 0.681818
                            print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] Vehicle {track_id} clocked at: {speed_mph:.2f} MPH")
                            data['speed_calculated'] = True

cap.release()
