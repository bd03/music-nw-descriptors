"""The paper's significance test: corrected resampled t-test with Holm adjustment."""
import numpy as np
from scipy import stats

# Five-fold cross-validation: each outer test fold is a quarter of its training set
TEST_TRAIN_RATIO = 1 / 4


def corrected_resampled_t_test(d, test_train_ratio=TEST_TRAIN_RATIO):
    """Nadeau and Bengio (2003) on the k fold-paired differences d.

    t = mean(d) / sqrt((1/k + n_test/n_train) * S^2), with S^2 the sample variance of d and k - 1
    degrees of freedom. Returns the mean difference, S, t and the two-sided p-value.
    """
    d = np.asarray(d, dtype=float)
    k = len(d)
    mean, sd = d.mean(), d.std(ddof=1)
    if sd == 0:  # all folds differ by the same amount
        return mean, sd, (0.0 if mean == 0 else np.copysign(np.inf, mean)), (1.0 if mean == 0 else 0.0)
    t = mean / np.sqrt((1 / k + test_train_ratio) * sd ** 2)
    return mean, sd, t, float(2 * stats.t.sf(abs(t), df=k - 1))


def holm(p):
    """Holm-adjusted p-values of one family of tests, in the order given."""
    p = np.asarray(p, dtype=float)
    m = len(p)
    adjusted = np.empty(m)
    running_max = 0.0
    for rank, i in enumerate(np.argsort(p, kind='stable')):
        running_max = max(running_max, min(1.0, (m - rank) * p[i]))
        adjusted[i] = running_max
    return adjusted
