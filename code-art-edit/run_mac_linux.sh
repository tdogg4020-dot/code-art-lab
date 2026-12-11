#!/usr/bin/env bash
cd "$(dirname "$0")"
if [ ! -d .venv ]; then
  echo "Setting up for the first time..."
  python3 -m venv .venv
  .venv/bin/python -m pip install --upgrade pip
fi
.venv/bin/python -m pip install -q -r requirements.txt
.venv/bin/python code_art_edit.py "$@"
[ -f code_art_edit.mp4 ] && (open code_art_edit.mp4 2>/dev/null || xdg-open code_art_edit.mp4 2>/dev/null)
