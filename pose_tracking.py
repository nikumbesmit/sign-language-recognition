"""Phase 3.1 | Compare the right wrist and shoulder in the webcam image.

Space freezes the preview and prints the reading. Press Space again to resume.
Q or Esc quits. The model stays beside this script. No frames are recorded.
"""
from hashlib import sha256
from pathlib import Path
import time
from urllib.request import urlopen

import cv2
import mediapipe as mp

vision = mp.tasks.vision
MODEL = Path(__file__).with_name("pose_landmarker_lite.task")
URL = ("https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
       "pose_landmarker_lite/float16/1/pose_landmarker_lite.task")
MODEL_SHA256 = "59929e1d1ee95287735ddd833b19cf4ac46d29bc7afddbbf6753c459690d574a"
WINDOW = "Phase 3.1 | Upper-body pose"

# Pose IDs refer to the person's own left and right, before mirroring.
LEFT_SHOULDER, RIGHT_SHOULDER = 11, 12
LEFT_ELBOW, RIGHT_ELBOW = 13, 14
LEFT_WRIST, RIGHT_WRIST = 15, 16
JOINTS = (LEFT_WRIST, LEFT_ELBOW, LEFT_SHOULDER,
          RIGHT_SHOULDER, RIGHT_ELBOW, RIGHT_WRIST)
MIN_VISIBILITY = 0.5  # Starting value for this preview. Try covering a wrist.


def get_model():
    """Check the exact Lite model before using it. Download only if absent."""
    if MODEL.is_file():
        if sha256(MODEL.read_bytes()).hexdigest() != MODEL_SHA256:
            raise SystemExit(f"Unexpected model contents. Move {MODEL} aside and retry.")
        return
    print("Downloading Google's Pose Landmarker Lite model (about 6 MB)...")
    try:
        with urlopen(URL, timeout=45) as response:
            data = response.read()
        if sha256(data).hexdigest() != MODEL_SHA256:
            raise ValueError("The download did not match the expected model.")
        temp = MODEL.with_suffix(".task.part")
        temp.write_bytes(data)
        temp.replace(MODEL)
    except (OSError, ValueError) as error:
        raise SystemExit(f"Model download failed: {error}\n"
                         f"Save this file beside the script as {MODEL.name}:\n{URL}")


def track(frame, detector, timestamp_ms):
    """Find one person, select visible joints and measure the right arm."""
    height, width = frame.shape[:2]
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    result = detector.detect_for_video(image, timestamp_ms)
    if not result.pose_landmarks:
        return {}, "No pose detected. Step back and face the camera."

    pose = result.pose_landmarks[0]  # First person, 33 landmarks
    points = {}
    for i in JOINTS:
        p = pose[i]
        if (p.visibility is not None and p.visibility >= MIN_VISIBILITY
                and 0 <= p.x < 1 and 0 <= p.y < 1):
            points[i] = (int(p.x * width), int(p.y * height))

    if RIGHT_SHOULDER not in points or RIGHT_WRIST not in points:
        return points, "Keep your right shoulder and wrist visible."

    # Measure using full-precision image coordinates. Pixel values are for drawing.
    wrist = pose[RIGHT_WRIST]
    shoulder = pose[RIGHT_SHOULDER]
    difference = wrist.y - shoulder.y  # Image y increases downwards.
    reading = (f"Right arm    Wrist y = {wrist.y:.3f}    Shoulder y = {shoulder.y:.3f}"
               f"    Difference = {difference:+.3f}")
    return points, reading


def preview(frame, points, reading, paused):
    """Connect adjacent joints only if both are visible. Mirror the display."""
    view = frame.copy()
    yellow = (0, 225, 255)
    for a, b in zip(JOINTS, JOINTS[1:]):
        if a in points and b in points:
            cv2.line(view, points[a], points[b], (190, 230, 65), 5, cv2.LINE_AA)
    for i, point in points.items():
        measured = i in (RIGHT_WRIST, RIGHT_SHOULDER)
        color = yellow if measured else (255, 255, 255)
        cv2.circle(view, point, 12 if measured else 8, (32, 25, 20), -1, cv2.LINE_AA)
        cv2.circle(view, point, 9 if measured else 5, color, -1, cv2.LINE_AA)

    view = cv2.flip(view, 1)
    h, w = view.shape[:2]
    view = cv2.resize(view, (960, round(h * 960 / w)))
    view = cv2.copyMakeBorder(view, 78, 0, 0, 0, cv2.BORDER_CONSTANT, value=(38, 29, 22))
    state = "FROZEN" if paused else "LIVE"
    cv2.putText(view, reading, (18, 31), cv2.FONT_HERSHEY_SIMPLEX, 0.68, yellow, 2, cv2.LINE_AA)
    cv2.putText(view, f"{state}     Difference = wrist y - shoulder y"
                "      Space: freeze / resume      Q: quit", (18, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 0.54, (240, 240, 240), 1, cv2.LINE_AA)
    return view


def main():
    get_model()
    options = vision.PoseLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(MODEL)),
        running_mode=vision.RunningMode.VIDEO,
        num_poses=1,
    )
    with vision.PoseLandmarker.create_from_options(options) as detector:
        camera = cv2.VideoCapture(0)
        paused = False
        last_ms = -1
        try:
            if not camera.isOpened():
                raise SystemExit("Close other camera apps and check camera permissions.")
            while True:
                if not paused:
                    ok, frame = camera.read()
                    if not ok:
                        raise SystemExit("Could not read a webcam frame.")
                    now_ms = int(time.monotonic() * 1000)
                    last_ms = max(now_ms, last_ms + 1)
                    points, reading = track(frame, detector, last_ms)

                cv2.imshow(WINDOW, preview(frame, points, reading, paused))
                key = cv2.waitKey(15)
                if key in (ord("q"), ord("Q"), 27):
                    break
                if key == ord(" "):
                    paused = not paused
                    if paused:
                        print(reading, flush=True)
                if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) == 0:
                    break
        finally:
            camera.release()
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
