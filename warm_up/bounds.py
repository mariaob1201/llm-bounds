"""Two-sided concentration bounds for the mean of n i.i.d. variables in [0, 1].

Each function returns t such that P(|sample mean - true mean| > t) <= delta.
"""
import numpy as np


def hoeffding(n, delta):
    """Uses only the range [0, 1]."""
    return np.sqrt(np.log(2 / delta) / (2 * n))


def bernstein(n, delta, var):
    """Uses the TRUE variance, which is unknown in practice (an "oracle" bound).

    Solves 2 exp(-n t^2 / (2 var + 2t/3)) = delta for t.
    """
    a = np.log(2 / delta) / n
    return a / 3 + np.sqrt((a / 3) ** 2 + 2 * var * a)


def empirical_bernstein(n, delta, sample_var):
    """Uses the sample variance (ddof=1), so it is computable from data alone.

    Maurer & Pontil (2009), Theorem 4, with delta split over the two sides.
    """
    log_term = np.log(4 / delta)
    return np.sqrt(2 * sample_var * log_term / n) + 7 * log_term / (3 * (n - 1))
