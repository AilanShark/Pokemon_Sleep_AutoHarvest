"""Native FullScreen anchors for Pokemon page reload."""
import cv2
import numpy as np
from patrol_guard import ROOT


def pokemon_point(native, camp, key):
    if native.shape[:2] != (2400, 3840):
        return None
    def match(name, x, y):
        file = ROOT / "patrol_data/datasets/fullscreen_20261203/return_probe" / (name + ".png")
        if not file.is_file():
            return False
        ref = cv2.imdecode(np.frombuffer(file.read_bytes(), np.uint8), 1)
        if ref is None:
            return False
        h, w = ref.shape[:2]
        return cv2.absdiff(native[y:y+h,x:x+w],ref).mean() < 5
    if key == "pokemon" and camp and match("pokemon",1280,2190):
        return (1380,2260)
    if key == "back" and not camp and match("header",1240,75) and match("back",1230,2210):
        return (1380,2290)
    return None


