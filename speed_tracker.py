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
# Calibrated against the 704x480 driveway zone. Cars now travel
# HORIZONTALLY through the frame (left-to-right or right-to-left).
# pts_source: the 4 corners of the measurement zone in the camera image,
# ordered clockwise (TL, TR, BR, BL).
# The 25-foot measured distance spans the LEFT edge to the RIGHT edge of
# this box, so we map that horizontal span onto the Y axis of the warped
# image — making ty the travel axis used for speed calculation.
pts_source = np.float32([[500, 1300], [1500, 1300], [1500, 1400], [500, 1400]])
scale = 10
distance_feet = 25
width_pixels = distance_feet * scale   # 250 px — lateral width of zone
height_pixels = 150                    # depth of zone (perpendicular to travel)

# Clockwise mapping: TL→(0,0), TR→(width,0), BR→(width,height), BL→(0,height)
# The left-to-right span of pts_source now maps to 0→width_pixels on the X
# axis, and the near-to-far depth maps to 0→height_pixels on Y.
# For horizontal tracking we measure travel along the X axis (tx).
pts_target = np.float32([
    [0,           0],            # TL
    [width_pixels, 0],           # TR
    [width_pixels, height_pixels],# BR
    [0,           height_pixels] # BL
])
matrix = cv2.getPerspectiveTransform(pts_source, pts_target)

# --- 2. INITIALIZE YOLO TRACKER ---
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

        # Draw the calibrated measurement zone (pts_source) in red.
        cv2.polylines(annotated, [pts_source.astype(np.int32)], isClosed=True, color=(0, 0, 255), thickness=2)

        # Draw a labeled grid for recalibrating pts_source.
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

            # Bottom-center of the bounding box as the ground contact point.
            bottom_center_x = (x1 + x2) / 2
            bottom_center_y = y2

            if track_id not in vehicle_data:
                vehicle_data[track_id] = {
                    'raw_entry_x': bottom_center_x,
                    'raw_entry_y': bottom_center_y,
                    'is_moving': False,
                    'entry_time': None,
                    'entry_tx': None,        # transformed X at zone entry
                    'latest_time': None,
                    'latest_tx': None,       # most recent transformed X in zone
                    'speed_calculated': False
                }

            data = vehicle_data[track_id]

            # Filter out parked / stationary objects.
            if not data['is_moving']:
                distance_moved = math.sqrt(
                    (bottom_center_x - data['raw_entry_x']) ** 2 +
                    (bottom_center_y - data['raw_entry_y']) ** 2
                )
                if distance_moved > MOTION_THRESHOLD_PIXELS:
                    data['is_moving'] = True
                else:
                    continue

            if data['is_moving']:
                point = np.array([[[bottom_center_x, bottom_center_y]]], dtype=np.float32)
                transformed_point = cv2.perspectiveTransform(point, matrix)
                tx, ty = transformed_point[0][0]

                current_time = time.time()

                # Check if the point is inside the measurement zone.
                # tx spans the 25-foot horizontal distance (0 → width_pixels).
                # ty spans the zone depth           (0 → height_pixels).
                if 0 <= tx <= width_pixels and 0 <= ty <= height_pixels:
                    if data['entry_time'] is None:
                        # First time we see this vehicle inside the zone.
                        data['entry_time'] = current_time
                        data['entry_tx']   = tx
                        data['latest_time'] = current_time
                        data['latest_tx']   = tx
                    else:
                        # Update the latest position while still in zone.
                        data['latest_time'] = current_time
                        data['latest_tx']   = tx

                # Speed calculation — fire once the vehicle has crossed
                # MIN_TRAVEL_FRACTION of the zone's horizontal span.
                if data['entry_time'] is not None and not data['speed_calculated']:
                    # Distance is measured along the horizontal (X) axis of
                    # the warped image, which corresponds to the 25-foot span.
                    distance_covered_pixels = abs(data['latest_tx'] - data['entry_tx'])

                    if distance_covered_pixels >= MIN_TRAVEL_FRACTION * width_pixels:
                        distance_covered_feet = distance_covered_pixels / scale
                        time_seconds = data['latest_time'] - data['entry_time']

                        if time_seconds > 0:
                            speed_fps = distance_covered_feet / time_seconds
                            speed_mph = speed_fps * 0.681818
                            print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] "
                                  f"Vehicle {track_id} clocked at: {speed_mph:.2f} MPH")
                            data['speed_calculated'] = True

cap.release()
