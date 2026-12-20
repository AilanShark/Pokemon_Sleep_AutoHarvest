"""Lossless evidence encoding. Worker threads have no device or file API.

Only the main controller commits the proof and diary in their original order.
A cache hit requires the same retained capture and matching immutable pixels.
"""
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

import patrol_guard as guard

_ENCODER = ThreadPoolExecutor(max_workers=2, thread_name_prefix="evidence-png")


def encode(pixels, default=False):
    ok, data = cv2.imencode(".png", pixels, [] if default else [cv2.IMWRITE_PNG_COMPRESSION, 1])
    if not ok:
        raise guard.GuardError("CAPTURE_INVALID：證據 PNG 編碼失敗")
    return data.tobytes()


def source(originals, ref):
    return next((old for normalized,old in reversed(originals) if normalized is ref),None)


class Prepared:
    """One post-dispatch slot. No input frame is added to the action ring."""
    def __init__(self, ref, original):
        self.ref = ref
        self.original = original
        self.a = ref.copy()
        self.b = original.copy() if original is not None else None
        self.a.setflags(write=False)
        if self.b is not None:
            self.b.setflags(write=False)
        self.left = _ENCODER.submit(encode,self.a,True)
        self.right = None if self.b is None else _ENCODER.submit(encode,self.b)

    def result(self, ref, original):
        if (ref is not self.ref or original is not self.original
                or ref.dtype!=self.a.dtype or not np.array_equal(ref,self.a)
                or original is not None and (original.dtype!=self.b.dtype
                                              or not np.array_equal(original,self.b))):
            return None
        return self.left.result(), self.right.result() if self.right is not None else None


def pair(ref, original):
    if original is None:
        return encode(ref), None
    # Caller retains both arrays until completion, no capture or mutation
    # is possible on the controller between submission and result().
    target = _ENCODER.submit(encode,original)
    return encode(ref), target.result()
