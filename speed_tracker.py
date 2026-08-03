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

# --- 1. CONFIGURATION FROM ENVIRONMENT VARIABLES ---
# Zone corners (clockwise: TL, TR, BR, BL) in camera pixel coordinates.
# Set these by reading the pixel grid on the debug snapshot.
# Example: ZONE_TL=262,88  ZONE_TR=370,88  ZONE_BR=370,158  ZONE_BL=262,158
def _parse_point(env_key, default):
    raw = os.environ.get(env_key, default)
    try:
        x, y = raw.split(',')
        return [float(x), float(y)]
    except Exception:
        sys.exit(f"Invalid value for {env_key}='{raw}'. Expected format: x,y  e.g. 262,88")

ZONE_TL = _parse_point('ZONE_TL', '262,88')
ZONE_TR = _parse_point('ZONE_TR', '370,88')
ZONE_BR = _parse_point('ZONE_BR', '370,158')
ZONE_BL = _parse_point('ZONE_BL', '262,158')

# Real-world distance that the zone spans horizontally, in feet.
ZONE_DISTANCE_FEET = float(os.environ.get('ZONE_DISTANCE_FEET', '25'))

# Internal scale: pixels per foot in the warped image. Higher = more precision.
ZONE_SCALE = float(os.environ.get('ZONE_SCALE', '10'))

# Depth of the warped zone image (perpendicular to travel direction), in pixels.
ZONE_DEPTH_PIXELS = float(os.environ.get('ZONE_DEPTH_PIXELS', '150'))

# A vehicle must cross this fraction of the zone before a speed is recorded.
MIN_TRAVEL_FRACTION = float(os.environ.get('MIN_TRAVEL_FRACTION', '0.8'))

# How many pixels a vehicle must move from its first-seen position before it
# is considered moving (filters out parked cars / false detections).
MOTION_THRESHOLD_PIXELS = float(os.environ.get('MOTION_THRESHOLD_PIXELS', '15'))

# --- 2. SET UP THE PERSPECTIVE MATRIX ---
# pts_source: zone corners in camera image space (clockwise TL→TR→BR→BL).
# pts_target: maps those corners into a flat top-down rectangle where the
#             horizontal axis (tx) represents the real-world travel distance.
pts_source = np.float32([ZONE_TL, ZONE_TR, ZONE_BR, ZONE_BL])
width_pixels = ZONE_DISTANCE_FEET * ZONE_SCALE   # e.g. 25 ft × 10 = 250 px
height_pixels = ZONE_DEPTH_PIXELS

pts_target = np.float32([
    [0,           0],             # TL
    [width_pixels, 0],            # TR
    [width_pixels, height_pixels],# BR
    [0,           height_pixels]  # BL
])
matrix = cv2.getPerspectiveTransform(pts_source, pts_target)

# --- 3. INITIALIZE YOLO TRACKER ---
print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] Loading YOLO model...")
model = YOLO('yolov8n.pt')
print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] Model loaded.")
print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] Config: zone TL={ZONE_TL} TR={ZONE_TR} BR={ZONE_BR} BL={ZONE_BL} | "
      f"{ZONE_DISTANCE_FEET}ft @ scale={ZONE_SCALE} | depth={ZONE_DEPTH_PIXELS}px | "
      f"min_travel={MIN_TRAVEL_FRACTION} | motion_threshold={MOTION_THRESHOLD_PIXELS}px")

# --- 4. VIDEO PROCESSING SETUP ---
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

# --- 5. DEBUG SNAPSHOTS & SPEED CAPTURES ---
SNAPSHOT_DIR = os.environ.get('SNAPSHOT_DIR', '/app/debug')
SNAPSHOT_INTERVAL_SECONDS = float(os.environ.get('SNAPSHOT_INTERVAL_SECONDS', 5))
os.makedirs(SNAPSHOT_DIR, exist_ok=True)

# Speed captures: full frame saved with MPH stamp each time a speed fires.
# Filenames: captures/2026-08-03_14-23-11_id4_28mph.jpg
CAPTURES_DIR = os.environ.get('CAPTURES_DIR', '/app/captures')
os.makedirs(CAPTURES_DIR, exist_ok=True)

last_snapshot_time = 0


def save_speed_capture(frame, box, track_id, speed_mph):
    """Save a full frame with the vehicle highlighted and speed stamped on it."""
    x1, y1, x2, y2 = [int(v) for v in box]
    capture = frame.copy()

    # Draw a bold green box around the vehicle
    cv2.rectangle(capture, (x1, y1), (x2, y2), (0, 255, 0), 4)

    # Build the label: speed + timestamp
    ts = time.strftime('%Y-%m-%d %H:%M:%S')
    label = f"{speed_mph:.1f} MPH"

    # Choose font scale based on bounding box width so it always fits
    box_w = max(x2 - x1, 1)
    font_scale = max(1.5, box_w / 200)
    thickness = max(2, int(font_scale * 2))
    font = cv2.FONT_HERSHEY_SIMPLEX

    # Measure text so we can draw a filled background behind it
    (tw, th), baseline = cv2.getTextSize(label, font, font_scale, thickness)
    pad = 10
    label_x = max(x1, 0)
    label_y = max(y1 - th - pad * 2, th + pad)  # above box, or below top edge

    # Black background pill behind the text
    cv2.rectangle(capture,
                  (label_x, label_y - th - pad),
                  (label_x + tw + pad * 2, label_y + baseline),
                  (0, 0, 0), cv2.FILLED)

    # White speed text
    cv2.putText(capture, label,
                (label_x + pad, label_y),
                font, font_scale, (255, 255, 255), thickness, cv2.LINE_AA)

    # Smaller timestamp in the bottom-left corner of the frame
    cv2.putText(capture, ts,
                (10, capture.shape[0] - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)

    # Save: captures/2026-08-03_14-23-11_id4_28mph.jpg
    ts_file = time.strftime('%Y-%m-%d_%H-%M-%S')
    filename = f"{ts_file}_id{track_id}_{int(speed_mph)}mph.jpg"
    filepath = os.path.join(CAPTURES_DIR, filename)
    cv2.imwrite(filepath, capture)
    print(f"[{ts}] Capture saved: {filename}")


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
                        distance_covered_feet = distance_covered_pixels / ZONE_SCALE
                        time_seconds = data['latest_time'] - data['entry_time']

                        if time_seconds > 0:
                            speed_fps = distance_covered_feet / time_seconds
                            speed_mph = speed_fps * 0.681818
                            print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] "
                                  f"Vehicle {track_id} clocked at: {speed_mph:.2f} MPH")
                            save_speed_capture(frame, box, track_id, speed_mph)
                            data['speed_calculated'] = True

cap.release()
