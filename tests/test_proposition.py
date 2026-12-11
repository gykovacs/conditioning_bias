"""
Tests of Proposition 1: a mid-point learner trained on the features coded the other way round
predicts a recoded record under '<=' as the original model predicts the record under '<', when
equally good splits do not have to be broken; scikit-learn breaks them by the order of its scan,
which recoding reverses, and then the retrained model is a different tree.
"""

import numpy as np
from sklearn.tree import DecisionTreeRegressor

from conditioning_bias import predict_operator


def test_recoding_swaps_the_operators():
    """A unique best split: the retrained model under '<=' is the original under '<'."""
    X = np.array([[1.0], [3.0], [5.0], [7.0]])
    y = np.array([0.0, 0.0, 1.0, 1.0])
    original = DecisionTreeRegressor(max_depth=1).fit(X, y)
    recoded = DecisionTreeRegressor(max_depth=1).fit(-X, y)
    X_new = np.array([[0.0], [2.0], [4.0], [6.0], [8.0]])  # 4 meets the threshold
    np.testing.assert_array_equal(predict_operator(recoded, -X_new, "<="),
                                  predict_operator(original, X_new, "<"))
    np.testing.assert_array_equal(predict_operator(recoded, -X_new, "<"),
                                  predict_operator(original, X_new, "<="))
    assert predict_operator(original, X_new, "<=")[2] != predict_operator(original, X_new, "<")[2]


def test_tie_breaking_between_equally_good_splits_is_not_recoding_invariant():
    """Two equally good splits: scikit-learn takes the first in its scan, so the model trained
    on the recoded data is not the mirror of the original (the assumption of Proposition 1)."""
    X = np.array([[0.0], [2.0], [4.0]])
    y = np.array([0.0, 1.0, 0.0])
    original = DecisionTreeRegressor(max_depth=1).fit(X, y)
    recoded = DecisionTreeRegressor(max_depth=1).fit(-X, y)
    assert original.tree_.threshold[0] == 1.0
    assert recoded.tree_.threshold[0] == -3.0  # the mirror of the original would be -1
    X_new = np.arange(5.0).reshape(-1, 1)
    assert not np.array_equal(predict_operator(recoded, -X_new, "<="),
                              predict_operator(original, X_new, "<"))
