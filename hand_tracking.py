"""Lesson 2 | Hold up one hand. Space freezes/resumes. Q quits.
The first run downloads Google's hand model. Webcam frames stay on your Mac.
"""
from pathlib import Path
import time
from urllib.request import urlopen
from zipfile import is_zipfile

import cv2
import mediapipe as mp

vision = mp.tasks.vision
MODEL = Path(__file__).with_name("hand_landmarker.task")
URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
       "hand_landmarker/float16/1/hand_landmarker.task")
WINDOW = "Lesson 2 | Hand landmarks"


def get_model():
    """Download the pretrained model once, next to this script."""
    if MODEL.is_file() and is_zipfile(MODEL):
        return
    print("Downloading the hand model from Google (about 8 MB)...")
    try:
        with urlopen(URL, timeout=45) as response:
            data = response.read()
        temp = MODEL.with_suffix(".task.part")
        temp.write_bytes(data)
        if not is_zipfile(temp):
            raise ValueError("Incomplete model file")
        temp.replace(MODEL)
    except (OSError, ValueError) as error:
        raise SystemExit(f"Model download failed: {error}\n"
                         f"Save this file beside the script as {MODEL.name}:\n{URL}")


def track(frame, detector, timestamp_ms):
    """Convert the webcam image to RGB, find one hand and measure point 8."""
    height, width = frame.shape[:2]
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    result = detector.detect_for_video(image, timestamp_ms)

    if not result.hand_landmarks:
        return [], "Show one hand to the camera"

    hand = result.hand_landmarks[0]   # First detected hand, with 21 points
    tip = hand[8]                     # Index fingertip
    y_pixels = int(tip.y * height)    # Fraction of the image height -> pixels

    # Convert every landmark to (x, y) for OpenCV drawing.
    points = [(int(p.x * width), int(p.y * height)) for p in hand]
    reading = f"Index tip  |  y = {tip.y:.3f}  |  Y = {y_pixels} px  |  height = {height} px"
    return points, reading


def preview(frame, points, reading, paused):
    """Draw on a copy. Only the preview is mirrored and resized."""
    view = frame.copy()
    if points:
        for edge in vision.HandLandmarksConnections.HAND_CONNECTIONS:
            cv2.line(view, points[edge.start], points[edge.end], (190, 230, 65), 4, cv2.LINE_AA)
        for point in points:
            cv2.circle(view, point, 7, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(view, points[8], 16, (0, 225, 255), -1, cv2.LINE_AA)

    view = cv2.flip(view, 1)
    h, w = view.shape[:2]
    view = cv2.resize(view, (960, round(h * 960 / w)))
    view = cv2.copyMakeBorder(view, 78, 0, 0, 0, cv2.BORDER_CONSTANT, value=(38, 29, 22))
    state = "FROZEN" if paused else "LIVE"
    cv2.putText(view, reading, (18, 31), cv2.FONT_HERSHEY_SIMPLEX,
                0.74, (0, 225, 255), 2, cv2.LINE_AA)
    cv2.putText(view, f"{state}     Space: freeze / resume      Q: quit", (18, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 0.54, (240, 240, 240), 1, cv2.LINE_AA)
    return view


def main():
    get_model()
    options = vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(MODEL)),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=1,
    )
    with vision.HandLandmarker.create_from_options(options) as detector:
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
                    # MediaPipe needs a later timestamp for each new frame.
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
