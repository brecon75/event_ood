"""Numerical/contract checks without downloading datasets or weights.

Run python -m unittest baseline_benchmark.test_adapters -v.
Real checkpoint integration is a separate --smoke runner invocation.
"""
import tempfile
from pathlib import Path
import unittest

import joblib
import numpy as np
import torch
from torch import nn

from baseline_benchmark.detectors import KNN, DIMEAdapter, Gaussian, PatchEmbedding, PatchCoreAdapter, FeatureFlow
from baseline_benchmark.run import Reservoir, metrics


class AdapterTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(17)
        np.random.seed(17)
        self.rng = np.random.default_rng(17)

    def test_knn_matches_exhaustive_normalized_kth_distance(self):
        x = self.rng.normal(size=(30, 8)).astype('float32')
        y = self.rng.normal(size=(7, 8)).astype('float32')
        fitted = KNN(3).fit(x)
        distances = ((KNN.normalize(y)[:, None] - KNN.normalize(x)[None]) ** 2).sum(-1)
        np.testing.assert_allclose(fitted.score(y), np.sort(distances)[:, 2], rtol=2e-6, atol=2e-6)
        with self.assertRaises(ValueError):
            KNN(50).fit(x)

    def test_dime_rank_and_distance_match_svd_projection(self):
        # Equal-energy orthogonal axes require rank >1 at 99%, catching upstream's mask bug.
        x = np.r_[np.eye(5), -np.eye(5)].astype('float32')
        x[:, -1] *= .001
        y = np.array([[0, 0, 0, 0, 10], [1, 0, 0, 0, 0]], dtype='float32')
        fitted = DIMEAdapter(.99).fit(x)
        self.assertEqual(fitted.rank, 4)
        np.testing.assert_allclose(fitted.score(y), [10, 0], atol=1e-8)

    def test_gaussian_scores_equal_quadratic_form(self):
        x = self.rng.normal(size=(40, 5)).astype('float32')
        detector = Gaussian().fit(x)
        y = x[:3] + 5
        residual = y - detector.model.location_
        reference = np.einsum('bi,ij,bj->b', residual, detector.model.precision_, residual)
        np.testing.assert_allclose(detector.score(y), reference)

    def test_patch_embedding_matches_upstream_full_extractor(self):
        from patchcore.patchcore import PatchCore
        from patchcore.common import FaissNN
        backbone = nn.Sequential(nn.Conv2d(3, 4, 3, padding=1), nn.Conv2d(4, 6, 3, stride=2, padding=1)).eval()
        image = torch.randn(2, 3, 8, 10)
        with torch.no_grad():
            first = backbone[0](image)
            second = backbone[1](first)
        adapter = PatchEmbedding({'0': 4, '1': 6}, dimension=12)
        actual = adapter({'0': first, '1': second})
        upstream = PatchCore(torch.device('cpu'))
        upstream.load(backbone=backbone, layers_to_extract_from=['0', '1'], device=torch.device('cpu'),
                      input_shape=(3, 8, 10), pretrain_embed_dimension=1024, target_embed_dimension=12,
                      nn_method=FaissNN(False, 2))
        expected = np.asarray(upstream._embed(image)).reshape(2, 80, 12)
        np.testing.assert_allclose(actual, expected, atol=1e-7)

    def test_patch_score_and_serialization(self):
        x = self.rng.normal(size=(100, 6)).astype('float32')
        y = self.rng.normal(size=(3, 8, 6)).astype('float32')
        detector = PatchCoreAdapter(.2).fit(x)
        distances = ((y[:, :, None] - detector.bank[None, None]) ** 2).sum(-1)
        expected = distances.min(-1).max(-1)
        np.testing.assert_allclose(detector.score(y), expected, atol=2e-5)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'patchcore.joblib'
            joblib.dump(detector, path)
            np.testing.assert_array_equal(detector.score(y), joblib.load(path).score(y))

    def test_flow_training_reload_and_batch_independence(self):
        x = self.rng.normal(size=(32, 8)).astype('float32')
        y = self.rng.normal(size=(4, 8)).astype('float32')
        detector = FeatureFlow(blocks=2, hidden=16, batch_size=8).fit(x)
        self.assertEqual(len(detector.losses), 4)
        self.assertTrue(np.isfinite(detector.losses).all())
        joint = detector.score(y)
        solo = np.concatenate([detector.score(row[None]) for row in y])
        np.testing.assert_allclose(joint, solo, rtol=2e-5, atol=2e-5)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'flow.joblib'
            joblib.dump(detector, path)
            np.testing.assert_allclose(joint, joblib.load(path).score(y), atol=1e-6)

    def test_reservoir_alignment_and_chunk_independence(self):
        a, b = Reservoir(15, 7), Reservoir(15, 7)
        data = np.arange(100)
        a.add({'x': data[:, None], 'id': data})
        for chunk in np.array_split(data, 13):
            b.add({'x': chunk[:, None], 'id': chunk})
        np.testing.assert_array_equal(np.sort(a.data['id']), np.sort(b.data['id']))
        np.testing.assert_array_equal(b.data['id'], b.data['x'][:, 0])
        self.assertEqual(b.seen, 100)

    def test_metrics_orientation(self):
        result = metrics(np.array([0, 1]), np.array([3, 4]), 2.)
        self.assertEqual(result['auroc'], 1.)
        self.assertEqual(result['fpr_at_95_ood_tpr'], 0.)
        self.assertEqual(result['corrupt_tpr_at_calibrated_threshold'], 1.)


if __name__ == '__main__':
    unittest.main()
