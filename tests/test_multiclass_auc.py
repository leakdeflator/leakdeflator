"""ROC AUC for more than two classes, scored for every bootstrap resample at once (M6 of the main bugs plan,
14 December 2026).

In Mahdi's PC test the planted Wine case (quality, 6 classes) took about 5 minutes to measure: the model fits take
about 1.5 seconds, and the rest was scikit-learn scoring each of the 2,000 resamples one at a time, because only
the two-class AUC had a fast version. The fast version must give the very same numbers, and the same missing
ones, as scoring each resample with scikit-learn.
"""
import warnings

import numpy as np
import pytest

from leakdeflator.core.evaluate import METRICS, PredictionSet, weighted_scores

AUC = METRICS["roc_auc"]


def one_by_one(ps: PredictionSet, weights: np.ndarray) -> np.ndarray:
    """Each resample scored on its own, the rows repeated as often as they were drawn (the slow, sure way)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return np.array([AUC(ps.subset(np.repeat(np.arange(len(ps)), row))) for row in weights])


def predictions(n=120, n_classes=6, seed=0, decimals=None, labels=None) -> PredictionSet:
    rng = np.random.default_rng(seed)
    classes = np.arange(n_classes) if labels is None else np.asarray(labels)
    y = rng.choice(classes, size=n, p=np.r_[0.03, np.full(n_classes - 1, 0.97 / (n_classes - 1))])
    logits = rng.normal(size=(n, n_classes)) + 1.5 * (y[:, None] == classes[None, :])
    proba = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)
    if decimals is not None:             # many ties, as a tree model gives
        proba = np.round(proba, decimals)
        proba /= proba.sum(axis=1, keepdims=True)
    return PredictionSet(rows=np.arange(n), y_true=y, proba=proba, classes=classes)


def draws(n, n_boot=300, seed=1) -> np.ndarray:
    return np.random.default_rng(seed).multinomial(n, np.full(n, 1 / n), size=n_boot)


@pytest.mark.parametrize("case", [
    dict(),                                       # a rare class: some resamples miss it and cannot be scored
    dict(n_classes=3, seed=4),
    dict(decimals=1, seed=2),                     # ties
    dict(labels=["3", "4", "5", "6", "7", "8"]),  # text labels, like Wine's quality read from a file
])
def test_every_resample_gets_the_same_score_as_scikit_learn(case):
    ps = predictions(**case)
    weights = draws(len(ps))
    fast, slow = weighted_scores(AUC, ps, weights), one_by_one(ps, weights)
    assert fast is not None
    assert np.array_equal(np.isnan(fast), np.isnan(slow))
    assert np.nanmax(np.abs(fast - slow)) < 1e-12


def test_a_resample_with_a_label_the_model_does_not_know_is_missing():
    ps = predictions(n=60, n_classes=4, seed=3)
    ps.y_true[5] = 9                                       # never seen in training
    weights = draws(len(ps), n_boot=200)
    fast, slow = weighted_scores(AUC, ps, weights), one_by_one(ps, weights)
    assert np.isnan(fast[weights[:, 5] > 0]).all()
    assert np.array_equal(np.isnan(fast), np.isnan(slow))
    assert np.nanmax(np.abs(fast - slow)) < 1e-12


def test_probabilities_that_do_not_add_up_to_one_are_left_to_scikit_learn():
    ps = predictions(n=40, n_classes=3)
    ps.proba = ps.proba * 0.9
    assert weighted_scores(AUC, ps, draws(len(ps), n_boot=5)) is None


def test_the_two_class_scores_are_unchanged():
    ps = predictions(n=80, n_classes=2, seed=5)
    weights = draws(len(ps), n_boot=200)
    fast, slow = weighted_scores(AUC, ps, weights), one_by_one(ps, weights)
    assert np.array_equal(np.isnan(fast), np.isnan(slow)) and np.nanmax(np.abs(fast - slow)) < 1e-12
