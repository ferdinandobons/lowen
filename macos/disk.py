"""Finder layout, in points. See Artwork.swift for the matching Retina background."""
import os

root = defines["work"]
# Lossless LZMA compression. The app runs from Applications after the copy.
format = "ULMO"
files = [os.path.join(root, "image", "Lowen.app")]
symlinks = {"Applications": "/Applications"}
icon = os.path.join(files[0], "Contents", "Resources", "AppIcon.icns")
background = os.path.join(root, "install.png")
window_rect = ((180, 160), (660, 386))
icon_locations = {"Lowen.app": (158, 207), "Applications": (502, 207)}
icon_size = 112
text_size = 14
