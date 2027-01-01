"""Phase 3.2 | Compare two estimates of the same wrist on one webcam frame.

Show just the selected hand and keep your upper body visible. R and L select
your physical side while live. Space freezes and prints. Q or Esc quits.
All coordinates refer to the original frame. Only the preview is mirrored.
"""
import math
import time

import cv2
import mediapipe as mp

import hand_tracking
import pose_tracking

vision = mp.tasks.vision
WINDOW = "Phase 3.2 | Wrist comparison"
HAND_WRIST = 0
POSE_WRISTS = {"Right": pose_tracking.RIGHT_WRIST, "Left": pose_tracking.LEFT_WRIST}
YELLOW = (0, 225, 255)
CYAN = (255, 220, 50)


def track(frame, hand_detector, pose_detector, timestamp_ms):
    """Both calls use exactly the same pixels and capture timestamp."""
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    hands = hand_detector.detect_for_video(image, timestamp_ms)
    pose = pose_detector.detect_for_video(image, timestamp_ms)
    return hands, pose


def inside_frame(p):
    return 0 <= p.x < 1 and 0 <= p.y < 1


def gap(hand, pose, width, height):
    """Return hand minus pose in original pixels, then the 2D distance."""
    dx = (hand.x - pose.x) * width
    dy = (hand.y - pose.y) * height
    return dx, dy, math.hypot(dx, dy)


def compare(hands, pose, side, width, height):
    """Use the side chosen by the signer. Keep the model's label independent."""
    if len(hands.hand_landmarks) != 1:
        return None, None, "Show only your " + side.lower() + " hand.", "No measurement"

    hand = hands.hand_landmarks[0][HAND_WRIST]
    labels = hands.handedness[0] if hands.handedness else []
    label = labels[0].category_name if labels else "unknown"
    status = f"Selected: {side}    Hand model label: {label}"
    if not inside_frame(hand):
        return None, None, status, "Hand wrist outside the frame"
    if not pose.pose_landmarks:
        return hand, None, status, "No pose detected. Keep your upper body in view."

    # Ignore off-screen and low-visibility pose wrists, as in pose_tracking.py.
    visible = {}
    for name, index in POSE_WRISTS.items():
        p = pose.pose_landmarks[0][index]
        if (inside_frame(p) and p.visibility is not None
                and p.visibility >= pose_tracking.MIN_VISIBILITY):
            visible[name] = p
    if side not in visible:
        return hand, None, status, f"Pose wrist unavailable. Show your {side.lower()} wrist."

    wrist = visible[side]
    dx, dy, distance = gap(hand, wrist, width, height)
    other = "Left" if side == "Right" else "Right"
    if other in visible and gap(hand, visible[other], width, height)[2] <= distance:
        return hand, wrist, status, "Pair unclear. Check R/L and keep the wrists apart."

    reading = f"dx = {dx:+.1f} px    dy = {dy:+.1f} px    Gap = {distance:.1f} px"
    return hand, wrist, status, reading


def preview(frame, comparison, side, paused):
    """A dot and a ring stay distinguishable even when both points coincide."""
    hand, wrist, status, reading = comparison
    height, width = frame.shape[:2]
    h = round(height * 960 / width)
    view = cv2.resize(cv2.flip(frame, 1), (960, h))
    for point, radius, color, thickness in [(wrist, 12, CYAN, 3), (hand, 5, YELLOW, -1)]:
        if point is not None:
            x = round((1 - point.x) * 959)
            y = round(point.y * (h - 1))
            cv2.circle(view, (x, y), radius, color, thickness, cv2.LINE_AA)

    view = cv2.copyMakeBorder(view, 113, 0, 0, 0, cv2.BORDER_CONSTANT, value=(38, 29, 22))
    state = "FROZEN" if paused else "LIVE"
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(view, f"{state}   |   {status}", (16, 25), font, 0.59, (245, 245, 245), 1, cv2.LINE_AA)
    cv2.putText(view, reading, (16, 57), font, 0.71, YELLOW, 2, cv2.LINE_AA)
    cv2.putText(view, "Hand: dot", (16, 91), font, 0.54, YELLOW, 1, cv2.LINE_AA)
    cv2.putText(view, "Pose: ring", (130, 91), font, 0.54, CYAN, 1, cv2.LINE_AA)
    controls = f"R/L: select while live ({side})    Space: freeze / resume    Q: quit"
    cv2.putText(view, controls, (258, 91), font, 0.54, (245, 245, 245), 1, cv2.LINE_AA)
    return view


def main():
    hand_tracking.get_model()
    pose_tracking.get_model()
    hand_options = vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(hand_tracking.MODEL)),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=2,  # Detect a second hand so we can skip ambiguous frames.
    )
    pose_options = vision.PoseLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(pose_tracking.MODEL)),
        running_mode=vision.RunningMode.VIDEO,
        num_poses=1,
    )
    with (
        vision.HandLandmarker.create_from_options(hand_options) as hand_detector,
        vision.PoseLandmarker.create_from_options(pose_options) as pose_detector,
    ):
        camera = cv2.VideoCapture(0)
        paused = False
        side = "Right"
        last_ms = -1
        try:
            if not camera.isOpened():
                raise SystemExit("Close other camera apps and check camera permissions.")
            while True:
                if not paused:
                    ok, frame = camera.read()
                    if not ok:
                        raise SystemExit("Could not read a webcam frame.")
                    last_ms = max(int(time.monotonic() * 1000), last_ms + 1)
                    hands, pose = track(frame, hand_detector, pose_detector, last_ms)
                    height, width = frame.shape[:2]
                    result = compare(hands, pose, side, width, height)

                cv2.imshow(WINDOW, preview(frame, result, side, paused))
                key = cv2.waitKey(15)
                if key in (ord("q"), ord("Q"), 27):
                    break
                if key == ord(" "):
                    paused = not paused
                    if paused:
                        hand, wrist, status, reading = result
                        print(f"\n{width}x{height}    {status}")
                        for name, p in [("Hand", hand), ("Pose", wrist)]:
                            if p is not None:
                                print(f"{name} wrist    x = {p.x:.5f}    y = {p.y:.5f}")
                        print(reading, flush=True)
                elif not paused and key in (ord("l"), ord("L"), ord("r"), ord("R")):
                    side = "Left" if chr(key).lower() == "l" else "Right"
                if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) == 0:
                    break
        finally:
            camera.release()
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
