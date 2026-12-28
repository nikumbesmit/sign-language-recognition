"""Lesson 3. Capture a two-hand movement as a (40, 126) NumPy array.

Keep this file beside hand_landmarker.task from the previous lesson.
Space starts a new take. Q quits. Only coordinates are saved, locally.
"""
from datetime import datetime
from pathlib import Path
import time

import cv2
import mediapipe as mp
import numpy as np

FOLDER = Path(__file__).resolve().parent
MODEL = FOLDER / "hand_landmarker.task"
FRAME_COUNT = 40
WINDOW = "Lesson 3 - Capture a movement"
vision = mp.tasks.vision


# Start reading here. These three functions turn detections into training inputs.
def hand_vector(hand):
    """One hand: 21 rows of x, y, z become a single vector of 63 numbers."""
    points = np.array([[p.x, p.y, p.z] for p in hand], dtype=np.float32)
    return points.flatten()


def frame_vector(result):
    """One frame: keep Left first and Right second, even if detection order changes."""
    hands = {}
    for hand, labels in zip(result.hand_landmarks, result.handedness):
        if labels and len(hand) == 21:
            side = labels[0].category_name
            hands[side] = hand_vector(hand)

    # Two missing hands, one missing hand or two identical labels all fail this check.
    if "Left" not in hands or "Right" not in hands:
        return None

    return np.concatenate((hands["Left"], hands["Right"]))


def save_sequence(frames):
    """Each row is one moment in time. The first row is the earliest."""
    sequence = np.stack(frames, axis=0)
    if sequence.shape != (FRAME_COUNT, 126) or not np.isfinite(sequence).all():
        raise ValueError("Unexpected coordinates. Nothing was saved.")

    folder = FOLDER / "sequences"
    folder.mkdir(exist_ok=True)
    filename = datetime.now().strftime("take_%Y%m%d_%H%M%S_%f.npy")
    path = folder / filename
    np.save(path, sequence, allow_pickle=False)

    print("\nFeatures per frame:", sequence.shape[1])
    print("Shape:", sequence.shape)
    print("Size:", sequence.size)
    print("Dimensions:", sequence.ndim)
    # For point 8, x is at index 8*3, y at 8*3+1 and z at 8*3+2.
    # The right hand starts 63 columns after the left.
    for side, column in [("Left", 25), ("Right", 88)]:
        start = sequence[0, column]
        end = sequence[-1, column]
        print(f"{side} index fingertip y: {start:.3f} -> {end:.3f}")
    print("Saved:", path, flush=True)
    return path


def preview(frame, result, status, count):
    """Draw the labels on a mirrored preview. The saved data stays unmirrored."""
    height, width = frame.shape[:2]
    view = cv2.resize(frame, (960, round(height * 960 / width)))
    view = cv2.flip(view, 1)
    h, w = view.shape[:2]
    for hand, labels in zip(result.hand_landmarks, result.handedness):
        if not labels or len(hand) != 21:
            continue
        side = labels[0].category_name
        color = (108, 240, 185) if side == "Left" else (70, 196, 255)
        points = [(w - 1 - int(p.x * w), int(p.y * h)) for p in hand]
        for edge in vision.HandLandmarksConnections.HAND_CONNECTIONS:
            cv2.line(view, points[edge.start], points[edge.end], color, 2, cv2.LINE_AA)
        for point in points:
            cv2.circle(view, point, 4, color, -1, cv2.LINE_AA)
        x, y = points[8]
        cv2.circle(view, (x, y), 9, color, 2, cv2.LINE_AA)
        origin = (max(3, min(x + 10, w - 65)), max(24, min(y - 9, h - 4)))
        cv2.putText(view, side, origin, cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(view, side, origin, cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA)

    view = cv2.copyMakeBorder(view, 84, 0, 0, 0, cv2.BORDER_CONSTANT, value=(37, 30, 23))
    cv2.putText(view, status, (20, 31), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (226, 245, 249), 2, cv2.LINE_AA)
    controls = f"{count:02d} / {FRAME_COUNT} frames     Space: start new take     Q: quit"
    cv2.putText(view, controls, (20, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (185, 190, 190), 1, cv2.LINE_AA)
    if count:
        cv2.rectangle(view, (0, 78), (round(w * count / FRAME_COUNT), 83), (108, 240, 185), -1)
    return view


def main():
    if not MODEL.is_file():
        raise SystemExit("Keep this script beside hand_landmarker.task from Lesson 2.")
    options = vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(MODEL)),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=2,
    )
    frames = []
    recording = False
    last_ms = -1
    with vision.HandLandmarker.create_from_options(options) as detector:
        camera = cv2.VideoCapture(0)
        try:
            if not camera.isOpened():
                raise SystemExit("Close other camera apps and check camera access.")
            while True:
                ok, frame = camera.read()
                if not ok:
                    raise SystemExit("No frame received from the webcam.")

                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                last_ms = max(last_ms + 1, time.monotonic_ns() // 1_000_000)
                result = detector.detect_for_video(image, last_ms)
                features = frame_vector(result)

                if recording:
                    if features is None:
                        # Start the count over so we never join two separated movements.
                        frames.clear()
                        status = "Waiting for Left and Right. Counting resumes automatically."
                    else:
                        frames.append(features)
                        status = "Recording. Move one hand slowly."
                        if len(frames) == FRAME_COUNT:
                            save_sequence(frames)
                            recording = False
                            status = "Saved! Check Terminal for the shape and fingertip positions."
                elif not frames:
                    status = "Show both hands, then press Space to record and save."
                    if features is not None:
                        status = "Ready! Press Space to record and save."

                cv2.imshow(WINDOW, preview(frame, result, status, len(frames)))
                key = cv2.waitKey(1)
                if key in (ord("q"), ord("Q"), 27):
                    break
                if key == ord(" "):
                    frames.clear()
                    recording = True
                if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) == 0:
                    break
        finally:
            camera.release()
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
