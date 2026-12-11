# Eye Loop

A seamless 24-second animation made entirely of characters, no webcam or tracking:

1. A realistic eye (detailed iris, veins, eyelashes, skin) made of `0 1 @ $ 8 W M` looks around and blinks
2. The camera dives into the pupil
3. The eye shatters like glass and the camera flies on through it
4. Into a 3D city at night: separate, detailed towers with lit windows, a skyline of thin pixel spires,
   street lamps, crosswalks, people walking on both pavements, and lightning in the distance
5. Numbers and pixels fall over everything; at the end it rushes toward the light,
   the eye re-forms, opens, and the loop starts again

All the code is in `ascii_eye_loop.py` (one file). Open it in Visual Studio Code to read or change it.

## What you need
- Python 3.10 or newer
- Internet the first time (to install three packages)

## Play it
**Windows:** double-click `run_windows.bat`
**Mac / Linux:** run `./run_mac_linux.sh`

Or by hand:
```
pip install -r requirements.txt
python ascii_eye_loop.py
```

| Key | Does |
|---|---|
| Space | Pause / play |
| F | Fullscreen |
| Q or Esc | Quit |

## Save it as a video
```
python ascii_eye_loop.py --export ascii_eye_loop.mp4
python ascii_eye_loop.py --export ascii_eye_loop.mp4 --loops 3
python ascii_eye_loop.py --export wide.mp4 --width 1280 --height 720
```
Exporting is not real time, so take your time; it saves every frame.

## Options
- `--width 720 --height 1280`: play bigger (slower on older computers)
- `--fps 60`: smoother playback if your computer keeps up
- `--fullscreen`

## Changing the timing
Near the bottom of the code is the **Timeline** section. It lists what happens at each second, and the
times are set in one line (`T_ZOOM0, T_BREAK, ...`). `city_z` sets how fast the camera moves,
`Lightning.STRIKES` sets when lightning hits, and the `City` class sets the street width (`ROAD`),
tower sizes and spacing, and how many people are walking (`n = 420`). The colours are at the top (`BRIGHT`, `DIM`, `GLOW`).

`preview.mp4` is one loop exported with this code.
