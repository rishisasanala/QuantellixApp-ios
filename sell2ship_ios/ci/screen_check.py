"""Tell what a Simulator screenshot of the app shows.

  app    the app's own screen: its navy status-bar strip and its navy
         bottom bar (also under the veil of one of the app's dialogs). On a
         cold Simulator the app can log a screen some seconds before it draws
         its first frame; a screenshot taken then is a blank white page,
         which is not "app".
  sheet  the iOS share sheet over the app: the navy status-bar strip is
         still there, the bottom bar is covered. The sheet can take some
         seconds to slide up on a busy Simulator.

usage: screen_check.py app|sheet <screenshot.png>   (exit 0: it shows that)
"""
from __future__ import annotations

import sys

from PIL import Image

NAVY = (0x09, 0x14, 0x28)


def _is_navy(px: tuple[int, int, int]) -> bool:
    """The app's navy, also under the dark veil a dialog of the app's puts over the screen."""
    if max(abs(a - b) for a, b in zip(px, NAVY)) <= 12:
        return True
    keep = px[2] / NAVY[2]  # how much of the navy the veil lets through
    return 0.2 <= keep <= 0.9 and all(abs(a - b * keep) <= 4 for a, b in zip(px, NAVY))


def _navy_share(img: Image.Image, top: float, bottom: float) -> float:
    """Share of a grid of points between two heights (0..1) that are the app's navy."""
    w, h = img.size
    points = [(int(w * (i + 0.5) / 40), int(h * (top + (bottom - top) * (j + 0.5) / 8)))
              for i in range(40) for j in range(8)]
    navy = sum(1 for p in points if _is_navy(img.getpixel(p)))
    return navy / len(points)


def shares(path: str) -> tuple[float, float]:
    """Navy shares of the status-bar strip (left and right of the camera) and of the bottom bar."""
    img = Image.open(path).convert("RGB")
    w, h = img.size
    left = img.crop((0, 0, int(w * 0.3), h))
    right = img.crop((int(w * 0.7), 0, w, h))
    top = (_navy_share(left, 0.005, 0.065) + _navy_share(right, 0.005, 0.065)) / 2
    return top, _navy_share(img, 0.885, 0.985)


def shows(kind: str, path: str) -> bool:
    try:
        top, bottom = shares(path)
    except Exception:
        return False
    if kind == "app":
        return top >= 0.5 and bottom >= 0.3
    if kind == "sheet":
        return top >= 0.5 and bottom < 0.1
    raise ValueError(kind)


if __name__ == "__main__":
    sys.exit(0 if shows(sys.argv[1], sys.argv[2]) else 1)
