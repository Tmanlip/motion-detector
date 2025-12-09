# Motion Detector

Minimal motion sensor system using your computer camera. It highlights motion regions and prints an alert when movement is detected. Requires Python and OpenCV.

## Setup

1. Install Python 3.11+ (or another supported version).
2. Create a virtual environment (recommended):
   ```bash
   python -m venv .venv
   .venv\\Scripts\\activate
   ```
3. Install dependencies:
   ```bash
   pip install opencv-python
   ```

## Usage

```bash
python motion_detector.py --display
```

Options:

- `--device`: index of the camera to read from (default `0`).
- `--min-area`: smallest contour area (in pixels) that triggers motion (default `500`).
- `--update-weight`: how strongly each frame updates the background model (see `cv2.accumulateWeighted`, default `0.2`).
- `--display`: show live video windows with drawn bounding boxes.

Press `q` in the video window or `Ctrl+C` in the terminal to stop the detector.

## Behavior

- The first captured frame seeds the background model.
- Motion is flagged when the camera feed deviates from the running background by a measurable contour.
- Display mode draws rectangles around motion regions and shows the binary threshold output.

