"""Verify the blend used by the frozen low-SNR experiment."""
import sys
from pathlib import Path
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from champion import apply_low_snr_residual


class LowSNRResidualTest(unittest.TestCase):
    def test_quarter_of_only_the_mp_delta_is_added(self):
        anchor = np.array([0., -.4, .6], dtype=np.float32)
        original = np.array([.4, -.2, .7], dtype=np.float32)
        trained = np.array([.8, .4, -.1], dtype=np.float32)
        expected = np.array([.1, -.25, .4], dtype=np.float32)
        np.testing.assert_allclose(apply_low_snr_residual(anchor, original, trained),
                                   expected, rtol=0, atol=1e-7)

    def test_limits_peak_by_scaling_the_whole_waveform(self):
        anchor = np.array([.5, -.25], dtype=np.float32)
        original = np.zeros_like(anchor)
        trained = np.array([3., 0.], dtype=np.float32)
        np.testing.assert_allclose(apply_low_snr_residual(anchor, original, trained),
                                   [.99, -.198], rtol=0, atol=1e-7)
        np.testing.assert_array_equal(apply_low_snr_residual(original, original, original), original)


if __name__ == '__main__':
    unittest.main()
