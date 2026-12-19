"""Frame scores: larger always means more anomalous. No class-label invention.

Upstream imports are pinned by sources.json. See README for reproduction scope.
"""
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch import nn
from sklearn.covariance import LedoitWolf

HERE = Path(__file__).resolve().parent
for path in [HERE / 'upstream/dime', HERE / 'upstream/patchcore/src',
             HERE / 'upstream/normflows']:
    sys.path.insert(0, str(path))


def matrix(x):
    x = np.ascontiguousarray(x, dtype=np.float32)
    if x.ndim != 2 or not len(x) or not np.isfinite(x).all():
        raise ValueError('Expected nonempty finite N x D features')
    return x


class KNN:
    """run_cifar.py normalization and FAISS kth squared-L2 distance.

    Upstream returns negative distance (ID positive); we reverse sign only.
    """
    def __init__(self, k=50):
        self.k = k

    @staticmethod
    def normalize(x):
        x = matrix(x)
        return np.ascontiguousarray(x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-10))

    def fit(self, x):
        import faiss
        x = self.normalize(x)
        if self.k < 1 or len(x) < self.k:
            raise ValueError(f'k={self.k} requires at least k fit frames; got {len(x)}')
        self.index = faiss.IndexFlatL2(x.shape[1])
        self.index.add(x)
        return self

    def score(self, x):
        return self.index.search(self.normalize(x), self.k)[0][:, -1]


class DIMEAdapter:
    def __init__(self, variance=0.99):
        self.variance = variance

    def fit(self, x):
        from dime import DIME
        x = torch.from_numpy(matrix(x)).double()
        # Upstream 1.0.1's float-rank selection uses argmax on a boolean mask
        # and selects rank 1 incorrectly. Compute the documented cumulative
        # uncentered SVD energy rank explicitly and use its supported int API.
        energy = torch.linalg.svdvals(x).square()
        if energy.sum() <= 0:
            raise ValueError('DIME cannot fit an all-zero embedding')
        self.rank = int(torch.searchsorted(energy.cumsum(0) / energy.sum(), self.variance)) + 1
        self.rank = min(self.rank, min(x.shape))
        self.model = DIME(explained_variance_threshold=self.rank).fit(x)
        return self

    def score(self, x):
        return self.model.distance_to_hyperplane(torch.from_numpy(matrix(x)).double()).numpy()


class Gaussian:
    """Single Gaussian with Ledoit-Wolf shrinkage, not class-conditional Lee et al."""
    def fit(self, x):
        self.model = LedoitWolf().fit(matrix(x))
        return self

    def score(self, x):
        return self.model.mahalanobis(matrix(x))


class MapProvider(nn.Module):
    def forward(self, maps):
        return maps


class PatchEmbedding:
    """Execute upstream PatchCore._embed on already-extracted host maps.

    Only the feature provider is replaced; patchify, multiscale alignment,
    adaptive feature pooling and aggregation all run upstream code.
    """
    def __init__(self, channels, dimension=384, device='cpu'):
        from patchcore.patchcore import PatchCore, PatchMaker
        from patchcore.common import Preprocessing, Aggregator
        self.model = PatchCore(torch.device(device))
        self.model.layers_to_extract_from = list(channels)
        self.model.patch_maker = PatchMaker(3, stride=1)
        self.model.forward_modules = nn.ModuleDict({
            'feature_aggregator': MapProvider(),
            'preprocessing': Preprocessing(list(channels.values()), 1024),
            'preadapt_aggregator': Aggregator(dimension),
        }).to(device)

    def __call__(self, maps):
        with torch.no_grad():
            features, shapes = self.model._embed(maps, detach=False, provide_patch_shapes=True)
        n = next(iter(maps.values())).shape[0]
        return features.reshape(n, shapes[0][0] * shapes[0][1], -1).cpu().numpy()


class PatchCoreAdapter:
    def __init__(self, coreset=0.01, device='cpu'):
        self.coreset, self.device = coreset, device

    def fit(self, x):
        from patchcore.sampler import ApproximateGreedyCoresetSampler
        from patchcore.common import NearestNeighbourScorer, FaissNN
        x = matrix(x)
        if not 0 < self.coreset < 1 or int(len(x) * self.coreset) < 1:
            raise ValueError('PatchCore coreset fraction must produce at least one reference patch')
        sampler = ApproximateGreedyCoresetSampler(self.coreset, torch.device(self.device))
        bank = sampler.run(x)
        self.bank_size = len(bank)
        self.bank = np.ascontiguousarray(bank)
        self.scorer = NearestNeighbourScorer(1, FaissNN(False, 4))
        self.scorer.fit([bank])
        return self

    def __getstate__(self):
        # The upstream scorer stores local lambdas; persist the reference bank
        # and rebuild its exact FAISS index on load instead of pickling lambdas.
        return {k: v for k, v in self.__dict__.items() if k != 'scorer'}

    def __setstate__(self, state):
        from patchcore.common import NearestNeighbourScorer, FaissNN
        self.__dict__.update(state)
        self.scorer = NearestNeighbourScorer(1, FaissNN(False, 4))
        self.scorer.fit([self.bank])

    def score(self, patches):
        from patchcore.patchcore import PatchMaker
        n, p, d = patches.shape
        scores = self.scorer.predict([matrix(patches.reshape(-1, d))])[0]
        # Official released _predict uses maximum patch score for image score.
        return PatchMaker(3).score(scores.reshape(n, p, 1))


class FeatureFlow:
    """Declared FDE-Glow reproduction using normflows primitives, not author code.

    L2-normalized frozen features, Gaussian base, 10 Glow-style vector blocks,
    one epoch Adam 1e-4. No augmentation/OOD exposure or validation early stop.
    """
    def __init__(self, blocks=10, hidden=2048, epochs=1, lr=1e-4,
                 batch_size=256, device='cpu'):
        self.blocks, self.hidden, self.epochs = blocks, hidden, epochs
        self.lr, self.batch_size, self.device = lr, batch_size, device

    def fit(self, x):
        import normflows as nf
        x = torch.from_numpy(KNN.normalize(x)).to(self.device)
        d = x.shape[1]
        if d % 2 or d < 2 or len(x) < 2:
            raise ValueError('Vector Glow requires even feature width and >=2 fit samples')
        flows = []
        for _ in range(self.blocks):
            # Density direction is inverse: ActNorm -> invertible linear -> coupling.
            network = nf.nets.MLP([d // 2, self.hidden, d], init_zeros=True)
            flows += [nf.flows.AffineCouplingBlock(network, scale_map='sigmoid'),
                      nf.flows.InvertibleAffine(d, use_lu=True), nf.flows.ActNorm((d,))]
        self.model = nf.NormalizingFlow(nf.distributions.DiagGaussian(d, trainable=False), flows).to(self.device)
        optimizer = torch.optim.Adam(self.model.parameters(), lr=self.lr)
        # Explicitly initialize ActNorm on clean fit data, never evaluation data.
        with torch.no_grad():
            self.model.log_prob(x[:max(2, self.batch_size)])
        self.losses = []
        self.model.train()
        for _ in range(self.epochs):
            order = torch.randperm(len(x), device=x.device)
            for batch in order.split(self.batch_size):
                loss = -self.model.log_prob(x[batch]).mean()
                if not torch.isfinite(loss):
                    raise FloatingPointError('Nonfinite flow training loss')
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                self.losses.append(float(loss.detach()))
        self.model.eval()
        return self

    def score(self, x):
        with torch.no_grad():
            x = torch.from_numpy(KNN.normalize(x)).to(self.device)
            return -self.model.log_prob(x).cpu().numpy()


class Suite:
    def __init__(self, k=50, coreset=0.01, device='cpu', flow_blocks=10, flow_hidden=2048):
        self.detectors = {
            'membrane_knn': ('membrane', KNN(k)),
            'spike_count_knn': ('spike', KNN(k)),
            'dime': ('ann', DIMEAdapter()),
            'gaussian_mahalanobis': ('ann', Gaussian()),
            'patchcore': ('patches', PatchCoreAdapter(coreset, device)),
            'fde_glow_reproduction': ('ann', FeatureFlow(blocks=flow_blocks, hidden=flow_hidden, device=device)),
        }
        self.timings = {}

    def fit(self, data):
        for name, (key, detector) in self.detectors.items():
            print(f'Fitting {name} on {data[key].shape}', flush=True)
            start = time.perf_counter()
            detector.fit(data[key])
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            self.timings[name] = {'fit_seconds': time.perf_counter() - start, 'score_seconds': 0., 'score_frames': 0}
        return self

    def score(self, data):
        result = {}
        for name, (key, detector) in self.detectors.items():
            start = time.perf_counter()
            score = np.asarray(detector.score(data[key]), dtype=np.float64).reshape(-1)
            if len(score) != len(data['ann']) or not np.isfinite(score).all():
                raise FloatingPointError(f'{name}: invalid frame scores')
            result[name] = score
            self.timings[name]['score_seconds'] += time.perf_counter() - start
            self.timings[name]['score_frames'] += len(score)
        return result
