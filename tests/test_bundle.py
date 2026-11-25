"""A random-forest bundle predicts like the fitted model and its contributions add up to the prediction."""
import numpy as np
import pandas as pd
import pytest

from livernoduleclf import bundle as bundles


def test_forest_bundle(tmp_path):
    ensemble = pytest.importorskip("sklearn.ensemble")
    rng = np.random.default_rng(0)
    X = rng.normal(size=(120, 4))
    y = (X[:, 0] + 0.5 * X[:, 1] * X[:, 2] + rng.normal(scale=0.5, size=120) > 0).astype(int)
    model = ensemble.RandomForestClassifier(n_estimators=20, max_depth=4, min_samples_leaf=3, random_state=0).fit(X, y)
    names = ["age", "fib4", "meld", "lesion_size"]
    folder = bundles.write(tmp_path / "forest", {"name": "forest", "classifier": "forest", "features": [bundles.feature_entry(n) for n in names]},
                           bundles.forest_trees(model))
    loaded = bundles.Bundle(folder)
    for row in X[:10]:
        prediction = loaded.predict(pd.Series(row, index=names))
        assert prediction.scale == "probability"
        assert abs(prediction.probability - model.predict_proba(row[None])[0, 1]) < 1e-9
        assert abs(prediction.base + sum(prediction.contributions.values()) - prediction.probability) < 1e-9
