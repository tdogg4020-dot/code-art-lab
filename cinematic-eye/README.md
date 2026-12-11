# Cinematic Eye (hand signal)

A big, detailed, glitchy crimson eye that follows the palm of your hand through your webcam.
The whole eye is printed out of characters: brackets, digits, letters and W's, with
falling number columns and glitch bursts. Recreated from the TikTok clip: OpenCV draws
everything, and Google's MediaPipe hand tracker finds your hand.

All the code is in `hand_signal.py` (one file, open it in any text editor or VS Code).

## What you need
- Python 3.10, 3.11 or 3.12 (from python.org)
- A webcam
- Internet the first time (it installs packages and downloads an 8 MB hand model)

## Run it
**Windows:** double-click `run_windows.bat`
**Mac / Linux:** open a terminal in this folder and run `./run_mac_linux.sh`

The first launch takes a minute or two while it sets itself up. After that it starts right away.
(Mac will ask for camera permission for your terminal the first time.)

Or by hand:
```
pip install -r requirements.txt
python hand_signal.py
```

## How to use it
Hold your palm up to the camera. The view is mirrored, like a mirror.
Move your palm inside the white box in the side panel and the eye looks where your hand goes.
When no hand is in view, the eye drifts around on its own and blinks.

| Key | Does |
|---|---|
| Q or Esc | Quit |
| G | Glitch effects on/off |
| F | Fullscreen on/off |

## Options
```
python hand_signal.py --demo          # no webcam: steer the eye with your mouse
python hand_signal.py --camera 1      # use a different webcam
python hand_signal.py --width 1600 --height 800
python hand_signal.py --fullscreen
python hand_signal.py --no-glitch
python hand_signal.py --cell 5x8        # smaller letters = more detail (slower)
python hand_signal.py --cell 8x14       # bigger letters = chunkier look (faster)
```

## Frame rate
The side panel shows four numbers: **Camera** (how fast your webcam delivers frames),
**Tracking rate** (how often the hand model runs), **Model time**, and **Render**
(how fast the window redraws). The camera and the model run on separate threads, and
the camera asks for 640x480 MJPG at 60 fps, so the preview should run at your webcam's full speed.

- Camera stuck at 30: that's your webcam's limit. Many only do 60 at 640x480 or lower:
  try `--cam-width 320 --cam-height 240`.
- Camera stuck around 5–15: the camera is dim (webcams slow down in low light). Turn on a lamp.
- Tracking rate low: try `--track-width 256`.
- Render low: try a smaller window, `--width 1024 --height 512`, or bigger letters, `--cell 8x14`.

## If something goes wrong
- **"No camera found"**: close other apps using the webcam (Zoom, Teams, OBS), or try `--camera 1`.
- **"Model download failed"**: download
  https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task
  and put it in a `models` folder next to `hand_signal.py`.
- **mediapipe won't install**: use Python 3.10–3.12; very new Python versions sometimes lag behind.

`preview.mp4` shows what it looks like (steered automatically, no camera).
