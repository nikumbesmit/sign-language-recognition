# Sign Language Recognition

A computer vision project exploring how to recognize individual American Sign Language signs from webcam video. The current prototype tracks one hand and shows how the index fingertip moves across frames. Sign classification is a future step.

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

Click the preview, then press **Space** to freeze or resume it. Press **Q** or **Esc** to quit. A frozen preview leaves the camera active. Both scripts process images locally and save no webcam footage.

## Reading the coordinates

OpenCV reads a frame and converts its colour channels from BGR to RGB. MediaPipe estimates 21 landmarks on a hand. The tracker selects landmark 8, the index fingertip, and converts its vertical position to pixels using `int(tip.y * height)`.

Move your index finger from the top to the bottom of the frame, pausing at three positions. The frame height stays constant while the fingertip's Y-coordinate increases. For example, an actual run with a 1080-pixel frame produced these readings.

| Position | Normalized y | Pixel row |
| --- | ---: | ---: |
| Near the top | 0.081 | 87 |
| Near the centre | 0.521 | 562 |
| Near the bottom | 0.988 | 1066 |

The terminal rounds the normalized values to three decimals. The pixel calculation uses the full precision of the estimate.

## Next milestone

Collect ordered sequences of landmarks from both hands. The eventual goal is to evaluate a word-level classifier using WLASL-100. No classifier has been trained yet.
