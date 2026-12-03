"""Comparison against the reference files in tests/data/, which were generated on beast.

Every reference test has two variants built on assert_matches_reference:
  - default (CI, laptops): a tolerance that absorbs float rounding on a different CPU;
  - @pytest.mark.bitwise: exact equality, run on beast with `pytest -m bitwise` (skipped by default, see
    pyproject.toml). That is the check that a code change leaves results bit-identical.
"""
import numpy as np

POSITIONS = dict(rtol=0.0, atol=1e-4)      # agent positions [m]
FIELDS = dict(rtol=1e-5, atol=1e-12)       # MFG fields (m_star, phi_grad) and solver residuals


def assert_matches_reference(got, ref, tol, bitwise, label):
    got, ref = np.asarray(got), np.asarray(ref)
    assert got.shape == ref.shape, f"{label}: shape {got.shape} vs reference {ref.shape}"
    diff = np.abs(got.astype(np.float64) - ref.astype(np.float64))
    max_diff = float(np.nanmax(diff)) if diff.size else 0.0
    if bitwise:
        assert np.array_equal(got, ref), f"{label}: not bit-identical to reference, max |diff| = {max_diff:.3e}"
    else:
        ok = np.allclose(got, ref, equal_nan=True, **tol)
        assert ok, f"{label}: max |diff| = {max_diff:.3e} exceeds rtol={tol['rtol']:g}, atol={tol['atol']:g}"
