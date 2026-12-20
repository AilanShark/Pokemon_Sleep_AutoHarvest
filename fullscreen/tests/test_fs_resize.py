from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
from sleep_vision import NATIVE, WORK, View, Vision


class ResizeTests(unittest.TestCase):
    def test_original_only_resized_once_with_or_without_correction(self):
        image = np.zeros((NATIVE[1], NATIVE[0], 3), np.uint8)
        for corrected in (False, True):
            with self.subTest(corrected=corrected):
                vision = Vision(ROOT)
                original_resize = cv2.resize
                def fit(frame, current):
                    self.assertTrue(np.array_equal(current, original_resize(
                        frame, WORK, interpolation=cv2.INTER_AREA)))
                    return (frame + 35, (35,)) if corrected else (frame, ())
                with patch.object(vision, '_normalise_illumination', side_effect=fit), \
                     patch.object(vision, '_hud_check', return_value=(False, False)) as hud, \
                     patch.object(cv2, 'resize', wraps=original_resize) as resize:
                    result = vision.inspect(image)
                    self.assertEqual(resize.call_count, 2 if corrected else 1)
                    self.assertTrue(np.all(hud.call_args.args[0] == (35 if corrected else 0)))
                    if corrected:
                        self.assertTrue(np.all(result.image == 0))
                    else:
                        self.assertIsNone(result.image)
                    vision.inspect(image)
                    self.assertEqual(resize.call_count, 2 if corrected else 1)
                    image[0,0,0] ^= 1
                    vision.inspect(image)
                    self.assertEqual(resize.call_count, 4 if corrected else 2)


if __name__ == "__main__":
    unittest.main()
