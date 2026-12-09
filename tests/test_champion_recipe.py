"""Check the published ensemble's fixed postprocessor against an archived test vector."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from champion import blend_waveforms


class ChampionRecipeTest(unittest.TestCase):
    def test_matches_historical_postprocessor(self):
        rng = np.random.default_rng(20261209)
        waves = rng.normal(0, .04, (3, 48000)).astype(np.float32)
        combined = blend_waveforms(waves)
        self.assertEqual(combined.dtype, np.float32)
        self.assertEqual(combined.shape, (48000,))
        positions = [0, 1, 2, 101, 1031, 15999, 37710, 47999]
        expected = np.array([-0.03839637339115143, -0.04389611631631851, -0.01889561302959919, 0.04067546874284744, -0.05621546506881714, 0.002704304177314043, 0.005835102405399084, 0.004488882143050432], dtype=np.float32)
        np.testing.assert_allclose(combined[positions], expected, rtol=1e-5, atol=1e-7)

    def test_preserves_silence_and_identical_model_output(self):
        for x in (np.zeros(48000, dtype=np.float32), np.linspace(-.1, .1, 48000, dtype=np.float32)):
            np.testing.assert_allclose(blend_waveforms(np.stack((x, x, x))), x, rtol=0, atol=1e-6)


if __name__ == '__main__':
    unittest.main()
