"""Detectors, reproducibility and additivity of the explanations (need PyTorch and shap)."""

import numpy as np
import pandas as pd
import pytest

from src.run_temporal import TemporalConfig, build_inputs

torch = pytest.importorskip("torch")


@pytest.fixture(scope="module")
def inputs(normal_df):
    return build_inputs(normal_df, tcfg=TemporalConfig(), with_signals=True)


def test_fit_and_stop_sequences_share_no_window(inputs):
    fit_last = inputs.ends["fit"].max()
    stop_first_window = inputs.ends["stop"].min() - pd.Timedelta("110min")
    assert stop_first_window > fit_last
    assert inputs.ends["val"].min() > inputs.ends["train"].max()


def test_lstm_training_is_reproducible_and_seed_dependent(inputs):
    from src.temporal_detectors import LSTMAEConfig, LSTMAutoencoder

    def scores(seed):
        m = LSTMAutoencoder(LSTMAEConfig(seed=seed, max_epochs=3, device="cpu"))
        return m.fit(inputs.feat["fit"], inputs.feat["stop"]).score(inputs.feat["test"][:200])

    a, b, c = scores(42), scores(42), scores(43)
    assert np.array_equal(a, b)
    assert not np.allclose(a, c)


def test_autoencoder_contributions_add_up_to_the_score(inputs):
    from src.explain import reconstruction_contributions
    from src.temporal_detectors import LSTMAEConfig, LSTMAutoencoder

    m = LSTMAutoencoder(LSTMAEConfig(seed=42, max_epochs=2, device="cpu")).fit(inputs.feat["fit"], inputs.feat["stop"])
    X, ends = inputs.feat["test"][:100], inputs.ends["test"][:100]
    contrib = reconstruction_contributions(m, X, ends, list(inputs.X_all.columns))
    assert np.allclose(contrib.sum(axis=1).to_numpy(), m.score(X), rtol=1e-5)


def test_tree_shap_reproduces_the_isolation_forest_score(inputs):
    pytest.importorskip("shap")
    from sklearn.ensemble._iforest import _average_path_length

    from src.detectors import IsolationForestDetector
    from src.explain import tree_shap

    det = IsolationForestDetector().fit(inputs.data.train)
    X = inputs.X_all.loc[inputs.ends["test"][:100]]
    contrib, base = tree_shap(det, X)
    path = base - contrib.sum(axis=1)
    score = 2 ** (-path / _average_path_length([256])[0])
    assert np.allclose(score.to_numpy(), det.score(X).to_numpy(), atol=1e-6)


def test_occlusion_of_all_groups_with_normal_values_lowers_an_anomalous_score(inputs):
    from src.detectors import IsolationForestDetector
    from src.explain import groups_of, occlusion

    det = IsolationForestDetector().fit(inputs.data.train)
    cols = list(inputs.X_all.columns)
    fill = inputs.data.train.median().to_numpy(dtype="float32")
    x = (fill + 8.0)[None, :]                                   # far from normal in every feature
    score_fn = lambda A: det.score(pd.DataFrame(A, columns=cols)).to_numpy()
    occ = occlusion(score_fn, x, {"all": list(range(len(cols)))}, fill, pd.DatetimeIndex(["2020-03-02"]))
    assert occ["all"].iloc[0] > 0
    assert set(sum(groups_of(cols).values(), [])) == set(range(len(cols)))   # every feature is in one group
