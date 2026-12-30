import numpy as np
import pytest
import jax
from sim.train_predictor import SPLITS, EXPERIMENT, extract_windows, init_params, forward
from sim.config import load_experiment
from sim.validate_predictor import summarize


def test_seeds_disjoint_and_complete():
    exp, cells = load_experiment(EXPERIMENT)
    assert sorted(sum(SPLITS.values(), [])) == exp["seeds"]
    assert len(cells) == 9
    assert SPLITS["test"] == [110, 111]
    assert SPLITS["val"] == [108, 109]


@pytest.mark.parametrize("n", [25, 50, 100])
@pytest.mark.parametrize("slot", [0.001, 0.002, 0.004])
def test_windows(n, slot):
    # Stationary agents on a line. Targets must use the current relative position.
    h = np.zeros((300, n, 2))
    h[:, :, 0] = np.arange(n)
    x, y = extract_windows(h, n, np.random.default_rng(42), 512, slot)
    assert x.shape == (512, 20) and y.shape == (512, 2)
    assert np.isfinite(x).all()
    assert np.all(y[:, 1] == 0) and np.all(y[:, 0] != 0)
    assert np.all(x.reshape(-1, 4, 5)[:, :, 3:] == 0)
    np.testing.assert_allclose(np.diff(x[:, 2::5], axis=1), n * slot, atol=2e-7)
    assert (np.abs(y[:, 0]) < 3).mean() > 0.4


def test_model_and_metrics():
    p = init_params(jax.random.PRNGKey(0), 128)
    assert [p[k].shape for k in ("W1", "W2", "W3")] == [(20, 128), (128, 128), (128, 2)]
    assert forward(p, np.zeros((7, 20), np.float32)).shape == (7, 2)
    m = summarize(np.array([1., 3., 5.]), np.array([0.5, 1., 2.]))
    assert m["mse_all_m2"] == 3 and m["mse_near1m_m2"] == 1 and m["mse_near2m_m2"] == 2
    with pytest.raises(ValueError):
        summarize(np.array([np.nan]), np.array([0.5]))


def test_export_uses_training_statistics(tmp_path, monkeypatch):
    pytest.importorskip("optax")
    from sim import train_predictor as train
    from sim.run import _load_npz
    monkeypatch.setattr(train, "MAX_EPOCHS", 1)
    rng = np.random.default_rng(17)
    x = rng.standard_normal((512, 20)).astype(np.float32)
    y = rng.standard_normal((512, 2)).astype(np.float32)
    data = {"train": (x, y, {}), "val": (x + 5, y - 5, {})}
    with jax.default_matmul_precision("highest"):
        report = train.fit(data, tmp_path)
    assert report["best_epoch_zero_based"] == 0
    with np.load(tmp_path / "best_normalized.npz") as best:
        np.testing.assert_array_equal(best["x_mean"], x.mean(0))
        np.testing.assert_array_equal(best["y_mean"], y.mean(0))
    exported = _load_npz(tmp_path / "predictor_v4.npz")
    assert np.isfinite(forward(exported, x)).all()
