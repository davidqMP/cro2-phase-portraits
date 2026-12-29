"""Checks of the model against formulas and independent calculations. Run: pytest"""

from dataclasses import replace

import numpy as np
import pytest
from scipy.special import j1

from macrospin import CRO2, E_CHARGE, HBAR, MU_0, _derivative, simulate

FIELD = 0.125 / MU_0  # 125 mT in A/m


def last(m, time):
    """Vectors of the last `time` nanoseconds (one vector per picosecond)."""
    return m[-round(1000 * time) :]


def test_equation_agrees_with_the_gilbert_form():
    """The explicit form must solve the implicit one, a linear system for dm/dt."""
    disc = replace(CRO2, alpha=0.1)
    n = np.array(disc.demagnetizing_factors)
    j = disc.spin_current(80e-6)
    for m in np.random.default_rng(1).normal(size=(20, 3)):
        m /= np.linalg.norm(m)
        h = np.array([0, 0, FIELD + disc.h_k * m[2]]) - disc.ms * n * m
        torque = -np.cross(m, h) + np.cross(m, np.cross(m, [0, 0, j]))
        cross_m = np.array([[0, -m[2], m[1]], [m[2], 0, -m[0]], [-m[1], m[0], 0]])
        expected = np.linalg.solve(
            np.eye(3) - disc.alpha * cross_m, disc.gamma * torque
        )
        result = _derivative(
            tuple(m),
            FIELD,
            j,
            disc.h_k,
            tuple(disc.ms * n),
            disc.alpha,
            disc.gamma / (1 + disc.alpha**2),
        )
        np.testing.assert_allclose(result, expected, rtol=1e-9)


def test_spin_current_agrees_with_slonczewski():
    """J = g hbar I / (e mu_0 M_s V) with Slonczewski's g for P = 1 and theta = 0."""
    p, cos = 1.0, 1.0
    g = 1 / (-4 + (1 + p) ** 3 * (3 + cos) / (4 * p**1.5))
    expected = g * HBAR * 80e-6 / (E_CHARGE * MU_0 * CRO2.ms * CRO2.volume)
    assert CRO2.spin_current(80e-6) == pytest.approx(expected)


def test_length_is_constant():
    _, m = simulate(CRO2, (0, 0.3, 1), FIELD, 80e-6, 50e-9)
    np.testing.assert_allclose(np.linalg.norm(m, axis=1), 1, atol=1e-12)


def test_energy_is_constant_without_damping_and_current():
    disc = replace(CRO2, alpha=0.0)
    _, m = simulate(disc, (0.5, 0.5, 0.7), FIELD, 0, 20e-9)
    n = np.array(disc.demagnetizing_factors)
    energy = -FIELD * m[:, 2] - disc.h_k / 2 * m[:, 2] ** 2 + disc.ms / 2 * m**2 @ n
    assert np.ptp(energy) < 1e-4 * disc.h_k


def test_error_falls_as_the_fourth_power_of_dt():
    ends = [
        simulate(CRO2, (0, 0.3, 1), FIELD, 80e-6, 1e-9, dt)[1][-1]
        for dt in (4e-12, 2e-12, 0.1e-12)
    ]
    coarse, fine = (np.linalg.norm(end - ends[2]) for end in ends[:2])
    assert 13 < coarse / fine < 19


@pytest.mark.parametrize("ratio", [1 / 12, 0.5, 1.0])
def test_demagnetizing_factors(ratio):
    """The closed form must agree with the integral over the two charged faces."""
    disc = replace(CRO2, diameter=1.0, thickness=ratio)
    q = np.linspace(1e-6, 500, 500_001)
    integrand = j1(q) ** 2 * (1 - np.exp(-2 * ratio * q)) / q**2
    integral = np.trapezoid(integrand, q) / ratio
    n_x, n_y, n_z = disc.demagnetizing_factors
    assert n_x == pytest.approx(integral, abs=1e-4)
    assert n_x + n_y + n_z == pytest.approx(1)


@pytest.mark.parametrize("field", [0, FIELD])
def test_frequency_of_small_oscillations(field):
    t, m = simulate(replace(CRO2, alpha=0.0), (0, 0.01, 1), field, 0, 50e-9)
    y = m[:, 1]
    k = np.nonzero((y[:-1] < 0) & (y[1:] >= 0))[0]
    zeros = t[k] - y[k] * (t[k + 1] - t[k]) / (y[k + 1] - y[k])
    frequency = (len(zeros) - 1) / (zeros[-1] - zeros[0])
    assert frequency == pytest.approx(CRO2.frequency(field), rel=1e-3)


@pytest.mark.parametrize("field", [0, FIELD])
def test_threshold_current(field):
    """1% below the threshold the oscillation decays; 1% above it grows."""
    for factor, grows in ((0.99, False), (1.01, True)):
        current = factor * CRO2.threshold_current(field)
        _, m = simulate(CRO2, (0, 1e-3, 1), field, current, 50e-9)
        angle = np.abs(m[:, 1])
        assert (angle[-5000:].max() > angle[:5000].max()) == grows


def test_reversal_without_field():
    _, m = simulate(CRO2, (0, 0.3, 1), 0, 400e-6, 10e-9)
    np.testing.assert_allclose(m[-1], (0, 0, -1), atol=1e-2)
    _, m = simulate(CRO2, (0, 0.3, -1), 0, -400e-6, 10e-9)
    np.testing.assert_allclose(m[-1], (0, 0, 1), atol=1e-2)


def test_in_plane_precession():
    """The orbit crosses the yz plane."""
    _, m = simulate(CRO2, (0, 0.1, -1), FIELD, 40e-6, 500e-9)
    orbit = last(m, 1)
    assert orbit[:, 0].min() < -0.5 and orbit[:, 0].max() > 0.5


@pytest.mark.parametrize("current", [80e-6, 150e-6])
def test_out_of_plane_precession(current):
    """The orbit stays on one side of the yz plane, chosen by the initial direction."""
    sides = []
    for y in (0.1, -0.1):
        _, m = simulate(CRO2, (0, y, -1), FIELD, current, 100e-9)
        orbit = last(m, 1)
        assert np.ptp(orbit[:, 2]) > 0.5
        assert np.all(orbit[:, 0] > 0) or np.all(orbit[:, 0] < 0)
        sides.append(np.sign(orbit[-1, 0]))
    assert sides[0] == -sides[1]


def test_canted_state():
    """m stops at the maximum energy: m_z = -H / (H_k + (N_x - N_y) M_s)."""
    _, m = simulate(CRO2, (0, 0.1, -1), FIELD, 800e-6, 40e-9)
    n_x, n_y, _ = CRO2.demagnetizing_factors
    m_z = -FIELD / (CRO2.h_k + (n_x - n_y) * CRO2.ms)
    assert np.ptp(last(m, 1), axis=0).max() < 1e-3
    assert m[-1, 2] == pytest.approx(m_z, rel=0.01)


def test_invalid_input():
    with pytest.raises(ValueError):
        simulate(CRO2, (0, 0, 0), 0, 0, 1e-9)
    with pytest.raises(ValueError):
        simulate(CRO2, (0, 0, 1), 0, 0, 1e-9, dt=0)
