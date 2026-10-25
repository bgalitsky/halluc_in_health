from pathlib import Path
import tempfile
import unittest
try:
    import numpy as np
except ImportError:
    np = None

from goal_inventor.cw import AlignedWhitening


@unittest.skipIf(np is None,"Optional numpy is not installed")
class WhiteningTests(unittest.TestCase):
    def test_covariance_alignment_and_serialization(self):
        rng = np.random.default_rng(7)
        latent = rng.normal(size=(300,3))
        x = latent@np.array([[2,1,0],[0,3,1],[1,0,2]])
        y = latent[:,:2]
        model = AlignedWhitening().fit(x[:240],y[:240])
        z = model.transform(x)
        np.testing.assert_allclose(np.cov(z[:240],rowvar=False),np.eye(3),atol=1e-8)
        for i in range(2):
            self.assertGreater(np.corrcoef(z[240:,i],y[240:,i])[0,1],0.9)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"model.npz"
            model.save(path)
            restored = AlignedWhitening.load(path)
            np.testing.assert_allclose(restored.transform(x),z)

    def test_singular_embeddings_are_rejected(self):
        with self.assertRaises(ValueError):
            AlignedWhitening().fit(np.ones((20,3)),np.arange(20).reshape(-1,1))


if __name__=="__main__":
    unittest.main()
