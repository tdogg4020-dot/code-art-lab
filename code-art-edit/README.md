# ~ art made with code ~

A 23-second, beat-synced montage edit in the style of the "art made with code" videos:
code scrolling behind, the title on top, and an app window ("Signal - Space") where
character-art scenes hard-cut on the beat with glitch hits.

It uses our own pieces:
- the realistic ASCII eye (gold and blue versions, with blink),
- the eye that dives, shatters and flies into the 3D city,
- the crimson hand-signal eye,

plus code remakes of the kinds of scenes in the example: reaching hands, a spinning
dopamine molecule, a 3D torus, a vortex, a nebula, gears, a node diagram, terminals,
spectrum bars, a wave terrain, static, a pixel cursor, a clock, and word cards
(SIGNAL, DOPAMINE, C8H11NO2, CODE, CODE/ART).

## The sound
The music is our own track, made by the code to sound like the sample you sent: the same
tempo (about 96 BPM, half-time) and the same dark notes (mostly D, moving to C, G# and A#,
with E in the intro). It's deep and heavy: a distorted 808 and a growling low synth that duck
under a deep kick, a thick low clap, dark hi-hats and a low drone, with most of the sound
sitting in the bass and low-mids like the sample.

Because the music and the video are built from the same timeline, they match perfectly:
- every cut lands on the beat and has its own glitch tick,
- every glitch happens in the sound and the picture at the same moment
  (bit-crush, stutter repeats, a silent drop right before the drop, a tape stop at the end),
- the eye dives during the breakdown and shatters on the impact when the beat comes back.

To use the sample's own audio instead: `python code_art_edit.py --use-sound`
(it then follows `sound.wav`, finding its hits and glitchy spots automatically).

## Make the video
**Windows:** double-click `run_windows.bat`. It renders `code_art_edit.mp4` (with sound) and opens it.
**Mac / Linux:** `./run_mac_linux.sh`

Rendering takes about a minute. Or by hand:
```
pip install -r requirements.txt
python code_art_edit.py                 # -> code_art_edit.mp4
python code_art_edit.py --play          # live preview, no sound
```

## Files
- `code_art_edit.py`: the edit itself: scenes, the shot list, the layout and the music
- `ascii_eye_loop.py`: the realistic eye, shatter and city (from our earlier project)
- `hand_signal.py`: the crimson eye (from our earlier project)
- Put your own `sound.wav` here to use `--use-sound`
- `preview.mp4`: the finished edit, with sound

## Change it
In `code_art_edit.py`, `GRID` lays out the sections in beats, `MONTAGE` lists the scenes used in
the fast-cut parts, and `make_track` is the music (drum pattern, bass notes, lead melody).
`T_BPM` sets the tempo for both the cuts and the music.
Change the title text in `_header`, the window name in `_titlebar`, and the tempo with `BPM`.
