"""
The data-generating process of the synthetic experiment.

Three continuous standard-normal features and one feature on an equidistant domain
{0, 1, ..., domain_size - 1}; the target is their sum plus Gaussian noise. Because the
process is known, every replicate gets a fresh, independent test set.
"""

import numpy as np

N_CONTINUOUS = 3
NOISE_STD = 0.5


def _features(rng, n_samples, domain_size):
    X_cont = rng.normal(size=(n_samples, N_CONTINUOUS))
    if domain_size is None:
        # negative control: the same range as the default domain, but continuous, so a
        # test value never coincides with a threshold
        X_last = rng.uniform(0, 10, size=n_samples)
        centre = 5.0
    else:
        levels = np.arange(domain_size) * 1.0
        X_last = rng.choice(levels, size=n_samples)
        centre = levels.mean()
    return X_cont, X_last, centre


def make_regression(n_samples, *, domain_size=11, random_state=None):
    """
    Returns X (n_samples, 4) and y; the last column of X is the equidistant feature
    (continuous if domain_size is None).
    """
    rng = np.random.RandomState(random_state)
    X_cont, X_last, _ = _features(rng, n_samples, domain_size)
    y = X_cont.sum(axis=1) + X_last
    y += rng.normal(scale=NOISE_STD, size=n_samples)
    return np.column_stack([X_cont, X_last]), y


def make_classification(n_samples, *, domain_size=11, random_state=None):
    """
    The regression process with a binary label: 1 if the centred latent score, with its
    own noise draw, is positive. Roughly balanced.
    """
    rng = np.random.RandomState(random_state)
    X_cont, X_last, centre = _features(rng, n_samples, domain_size)
    latent = X_cont.sum(axis=1) + (X_last - centre)
    latent += rng.normal(scale=NOISE_STD, size=n_samples)
    return np.column_stack([X_cont, X_last]), (latent > 0).astype(int)
