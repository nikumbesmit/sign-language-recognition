"""Lesson 1: See how individual frames become a video.

Run in Terminal with: python webcam.py
Space freezes or resumes the preview. Q closes it.
The camera stays on while frozen. No images are saved or transmitted.
"""

import cv2


def main():
    camera = cv2.VideoCapture(0)  # 0 selects the first camera.
    window = "Sign recognition | Lesson 1"
    paused = False
    first_frame = True

    try:
        if not camera.isOpened():
            raise SystemExit(
                "Could not open the camera. Check camera access in System Settings "
                "> Privacy & Security > Camera, then restart Terminal and retry."
            )

        while True:
            # Read one image at a time. While paused, keep the previous image.
            if not paused:
                ok, frame = camera.read()
                if not ok:
                    raise SystemExit("No frame received. Close other camera apps and retry.")

                if first_frame:
                    print("Frame shape (height, width, channels):", frame.shape)
                    print("Click the video window. Space freezes or resumes. Q quits.")
                    first_frame = False

            preview = make_preview(frame, paused)
            cv2.imshow(window, preview)

            # waitKey also lets OpenCV update the window and handle keyboard input.
            key = cv2.waitKey(15)
            if key in (ord("q"), ord("Q"), 27):  # 27 is Escape.
                break
            if key == ord(" "):
                paused = not paused
            if cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) == 0:
                break
    finally:
        # Give the camera back to other apps, even if an error occurs.
        camera.release()
        cv2.destroyAllWindows()


def make_preview(frame, paused):
    """Mirror only the display, leaving the original data unchanged."""
    preview = cv2.flip(frame, 1)
    height, width = preview.shape[:2]
    if width > 960:
        preview = cv2.resize(preview, (960, round(960 * height / width)))

    # Add the controls on a dark strip so they stay readable in bright rooms.
    status = "FROZEN" if paused else "LIVE"
    label = f"{status}   |   Space: freeze/resume   |   Q: quit"
    cv2.rectangle(preview, (0, 0), (preview.shape[1], 40), (30, 30, 30), -1)
    cv2.putText(preview, label, (12, 27), cv2.FONT_HERSHEY_SIMPLEX,
                0.6, (255, 255, 255), 1, cv2.LINE_AA)
    return preview


if __name__ == "__main__":
    main()
