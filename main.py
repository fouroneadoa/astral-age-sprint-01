#!/usr/bin/env python3
"""Astral Age Sprint entry point (standard library only).

Copies the pre-rendered keyframes sheet (keyframes.jpg, made from video.mp4
with the exact commands in RULES.txt) to the grader output directory and
prints its path.
"""
import os
import shutil

out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR") or os.environ.get("OUT_DIR") or "/output"
out = os.path.join(out_dir, "entry.png")
shutil.copyfile(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "keyframes.jpg"),
    out,
)
print(out)
