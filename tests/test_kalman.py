"""Step 7b: constant-velocity Kalman filter (fused at capture time, pure prediction)."""

import numpy as np
import pytest

from control.tracking import ConstantVelocityKF, cv_matrices

SIGMA = 0.5e-3           # m, camera noise per axis
V = np.array([0.0, 0.2, 0.0])
P0 = np.array([0.5, -0.3, 0.04])
PERIOD = 0.05            # s, 20 Hz images


def _run(seed, n=60, sigma=SIGMA):
    rng = np.random.default_rng(seed)
    kf = ConstantVelocityKF(sigma_meas=SIGMA)
    t = 0.003 + PERIOD * np.arange(n)
    z = P0 + t[:, None] * V + rng.normal(0, sigma, (n, 3))
    est = []
    for tk, zk in zip(t, z):
        assert kf.update(tk, zk)
        est.append(kf.x.copy())
    return kf, t, z, np.array(est)


def test_cv_matrices():
    F, Q = cv_matrices(0.1, 2.0)
    x = np.array([1, 2, 3, 0.5, -1, 0], float)
    np.testing.assert_allclose(F @ x, [1.05, 1.9, 3, 0.5, -1, 0])
    np.testing.assert_allclose(Q, Q.T)
    assert np.all(np.linalg.eigvalsh(Q) >= -1e-15)
    np.testing.assert_allclose(Q[0, 0], 2.0 * 0.1 ** 3 / 3)


def test_noise_free_constant_velocity_is_exact():
    kf, t, _, est = _run(0, sigma=0.0)
    np.testing.assert_allclose(est[-1, :3], P0 + t[-1] * V, atol=1e-6)
    np.testing.assert_allclose(est[-1, 3:], V, atol=1e-5)


def test_converges_and_reduces_noise_vs_raw_measurements():
    """After the first second: velocity within 5 mm/s, position noise < 0.75 x raw (0.63 measured)."""
    errs_raw, errs_kf, v_err = [], [], []
    for seed in range(20):
        kf, t, z, est = _run(seed)
        truth = P0 + t[:, None] * V
        late = t > 1.0
        errs_raw.append(np.linalg.norm(z[late] - truth[late], axis=1))
        errs_kf.append(np.linalg.norm(est[late, :3] - truth[late], axis=1))
        v_err.append(np.linalg.norm(est[late, 3:] - V, axis=1))
    rms = lambda e: np.sqrt(np.mean(np.concatenate(e) ** 2))  # noqa: E731
    assert rms(errs_kf) < 0.75 * rms(errs_raw)
    assert rms(v_err) < 5e-3  # 3.2 mm/s measured: x 113 ms = 0.4 mm of prediction error
    # the filter's own covariance is consistent with its error (within a factor 2)
    kf, *_ = _run(0)
    ratio = np.sqrt(np.trace(kf.P[:3, :3])) / rms(errs_kf)
    assert 0.5 < ratio < 2.0


def test_prediction_is_unbiased_at_constant_velocity():
    """Predict 113 ms ahead (80 ms latency + mean image age + one tick): zero-mean error."""
    h = 0.113
    errs = []
    for seed in range(300):
        kf, t, _, _ = _run(seed, n=40)
        p, v, P = kf.predict(t[-1] + h)
        errs.append(p - (P0 + (t[-1] + h) * V))
    errs = np.array(errs)
    sem = errs.std(axis=0, ddof=1) / np.sqrt(len(errs))
    assert np.all(np.abs(errs.mean(axis=0)) < 4 * sem)          # no bias
    assert np.sqrt(np.mean(np.sum(errs ** 2, axis=1))) < 1.5e-3  # and small (raw noise is 0.87 mm 3-D)


def test_predict_is_pure_and_out_of_order_is_dropped():
    kf, t, _, _ = _run(1, n=10)
    x, P, t_state = kf.x.copy(), kf.P.copy(), kf.t
    kf.predict(t[-1] + 0.5)                      # predicting to "now" must not move the state
    np.testing.assert_array_equal(kf.x, x)
    np.testing.assert_array_equal(kf.P, P)
    assert not kf.update(t[-2], [9.0, 9.0, 9.0])  # older capture than the state: ignored
    assert not kf.update(t_state, [9.0, 9.0, 9.0])  # duplicate stamp: ignored
    np.testing.assert_array_equal(kf.x, x)
    assert kf.n_updates == 10


def test_missing_measurement_only_grows_uncertainty():
    kf, t, _, _ = _run(2, n=30)
    _, _, P_next = kf.predict(t[-1] + PERIOD)
    _, _, P_gap = kf.predict(t[-1] + 3 * PERIOD)   # two images dropped
    assert np.trace(P_gap) > np.trace(P_next)
    z = P0 + (t[-1] + 3 * PERIOD) * V
    assert kf.update(t[-1] + 3 * PERIOD, z)          # fusing after the gap works normally
    np.testing.assert_allclose(kf.x[3:], V, atol=3e-3)


def test_predict_before_init_raises():
    with pytest.raises(ValueError):
        ConstantVelocityKF().predict(0.0)


def test_predict_back_in_time_raises():
    """A prediction before the last fused image = vision/robot clock offset: refuse."""
    kf, t, _, _ = _run(3, n=5)
    kf.predict(t[-1])  # same time is fine
    with pytest.raises(ValueError, match="clock offset"):
        kf.predict(t[-1] - 0.01)
