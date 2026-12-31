# Sign Language Recognition

This project explores how to recognize individual American Sign Language signs from webcam video. The prototype tracks hand landmarks and records two-hand movements as sequences of coordinates. A separate upper-body preview measures how high the right wrist is relative to the shoulder. Sign classification is a future step.

## Try it locally

Use Python 3.12 on a computer with a webcam. The prototype has been tested on an Apple Silicon Mac.

```bash
git clone https://github.com/nikumbesmit/sign-language-recognition.git
cd sign-language-recognition
conda create -n sign_language python=3.12 pip -y
conda activate sign_language
python -m pip install -r requirements.txt
python hand_tracking.py
```

If the environment already exists, skip the `conda create` command. The first run downloads the [MediaPipe Hand Landmarker](https://developers.google.com/edge/mediapipe/solutions/vision/hand_landmarker) model from Google into the project folder. On macOS, allow camera access for the app running Python.

| Script | What to try |
| --- | --- |
| `python webcam.py` | Check the camera and read the frame dimensions in Terminal. |
| `python hand_tracking.py` | Hold up one hand. Follow the yellow marker on the index fingertip and read its vertical position. |
| `python pose_tracking.py` | Raise and lower your right wrist. Compare the two yellow markers on your wrist and shoulder. |

Run one preview at a time. Click the preview, then press **Space** to freeze or resume it. Press **Q** or **Esc** to quit. A frozen preview leaves the camera active. All three previews process images locally and save no webcam footage.

## Reading the coordinates

OpenCV reads a frame and converts its colour channels from BGR to RGB. MediaPipe estimates 21 landmarks on a hand. The tracker selects landmark 8, the index fingertip, and converts its vertical position to pixels using `int(tip.y * height)`.

Move your index finger from the top to the bottom of the frame, pausing at three positions. The frame height stays constant while the fingertip's Y-coordinate increases. For example, an actual run with a 1080-pixel frame produced these readings.

| Position | Normalized y | Pixel row |
| --- | ---: | ---: |
| Near the top | 0.081 | 87 |
| Near the centre | 0.521 | 562 |
| Near the bottom | 0.988 | 1066 |

The terminal rounds the normalized values to three decimals. The pixel calculation uses the full precision of the estimate.

## Measure wrist height relative to the shoulder

Run `python pose_tracking.py` from the project folder. On first use, the script downloads [MediaPipe Pose Landmarker Lite](https://developers.google.com/edge/mediapipe/solutions/vision/pose_landmarker) from Google. It checks the SHA-256 digest of `pose_landmarker_lite.task` before loading it and reuses the file on later runs.

Face the camera with both shoulders, elbows and wrists in view. The preview draws up to six points for one person. Press **Space** to freeze the preview and print the right-arm reading. Press **Space** again to resume.

The script calculates `wrist.y - shoulder.y` before rounding. Image y increases downwards, so a negative difference means the wrist is above the shoulder. These readings came from a webcam test on a MacBook Air M4.

| Right wrist position | Wrist y | Shoulder y | Difference |
| --- | ---: | ---: | ---: |
| Above the shoulder | 0.266 | 0.588 | −0.322 |
| Near shoulder height | 0.566 | 0.575 | −0.009 |
| Below the shoulder | 0.743 | 0.441 | +0.302 |

**Missing points.** The preview draws a joint only when it is inside the frame and its visibility score is at least 0.5. Moving the right wrist out of view replaced the reading with a prompt. The reading returned when the wrist came back into view.

**Camera distance.** In a second test, the vertical gap measured 34.2% of the image height near the camera and 24.0% farther away. The measurement still depends on how large the signer appears in the frame. The pose preview runs independently and leaves the hand-only recordings unchanged.

## Record a two-hand movement

Run the single-hand tracker once to download the model. Quit its preview, then run the collector.

```bash
python collect_sequence.py
```

1. Hold both hands in view until the preview recognises a left and a right hand.
2. Press **Space** and move one hand slowly. The counter restarts if a hand disappears or both hands receive the same label.
3. After 40 consecutive valid frames, the collector saves one recording under `sequences/take_*.npy`. Press **Space** for another recording or **Q** to quit.

Each frame contains 21 landmarks per hand with three coordinates each. Columns 0–62 contain the hand labelled left and columns 63–125 contain the hand labelled right. The collector keeps this order even if MediaPipe returns the hands in the opposite order. Only the preview is mirrored.

| Array | Shape | Interpretation |
| --- | --- | --- |
| One hand | `(21, 3)` | Each landmark has x, y and relative depth z. |
| One frame | `(126,)` | Flatten both hands and concatenate them. |
| One take | `(40, 126)` | Stack 40 frames in capture order for 5,040 float32 values. |

Recordings contain coordinates only. Git ignores the downloaded model and local recordings. The current collector requires both hands throughout the take and stores no timestamps, so 40 frames may cover different durations.

## Analyse four takes

Record four two-hand movements, then start JupyterLab from the project folder.

```bash
python -m jupyterlab inspect_sequences.ipynb
```

Run [the notebook](inspect_sequences.ipynb) from top to bottom. It reads the first four timestamped takes, validates their shapes and checks for non-finite values. The resulting array has shape `(4, 40, 126)`, with one axis each for takes, frames and features. Columns 25 and 88 hold the left and right index fingertip y-coordinates.

### What the endpoints miss

In one test, the right index fingertip started at y = 0.6023, reached its highest point at frame 12 with y = 0.1269, and finished at y = 0.5210. Its **vertical range was 47.54% of the image height**, even though it ended only **8.13% of the image height above its starting position**. The plot keeps smaller y-values at the top to match the camera view.

## Next milestone

Compare wrist positions from the hand and pose trackers on the same frames. Check left and right hand labels and how each tracker handles missing wrists before combining their outputs. The longer-term goal is to evaluate a word-level classifier using WLASL-100. The current recordings are unlabelled and no classifier has been trained yet.
