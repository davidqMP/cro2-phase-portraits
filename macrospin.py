"""Macrospin of a CrO2 nanoparticle driven by a field and a spin-polarized current.

The analyzer of a spin valve is idealized as one nanoparticle, and the nanoparticle
as one macrospin: a classical vector of fixed length, m = M / Ms, that obeys the
Landau-Lifshitz-Gilbert (LLG) equation with the spin-transfer torque.

Axes: x is the normal of the nanoparticle and z is its easy axis. The external
field and the polarization of the current are parallel to z.
"""

from dataclasses import dataclass

import numpy as np
from numba import njit
from scipy.special import ellipe, ellipk

HBAR = 1.054571817e-34  # reduced Planck constant (J s)
E_CHARGE = 1.602176634e-19  # elementary charge (C)
MU_B = 9.2740100783e-24  # Bohr magneton (J/T)
MU_0 = 4e-7 * np.pi  # vacuum permeability (T m/A)


@dataclass(frozen=True)
class Nanoparticle:
    """Disc in the yz plane whose easy axis is z."""

    ms: float  # saturation magnetization (A/m)
    k1: float  # uniaxial anisotropy constant (J/m^3)
    alpha: float  # Gilbert damping
    g: float  # g factor
    eta: float  # efficiency of the spin transfer
    diameter: float  # (m)
    thickness: float  # (m)

    @property
    def gamma(self):
        """Gyromagnetic ratio (m/(A s))."""
        return self.g * MU_B * MU_0 / HBAR

    @property
    def h_k(self):
        """Anisotropy field H_k (A/m)."""
        return 2 * self.k1 / (MU_0 * self.ms)

    @property
    def volume(self):
        return np.pi / 4 * self.diameter**2 * self.thickness

    @property
    def demagnetizing_factors(self):
        """N_x, N_y and N_z of a uniformly magnetized disc."""
        p = self.thickness / self.diameter
        k2 = 1 / (1 + p**2)
        n_x = 1 - 4 / (3 * np.pi * p) * (
            np.sqrt(1 + p**2) * (p**2 * ellipk(k2) + (1 - p**2) * ellipe(k2)) - 1
        )
        return n_x, (1 - n_x) / 2, (1 - n_x) / 2

    def spin_current(self, current):
        """Modulus J of the spin-current vector (A/m) for a current I (A)."""
        return self.eta * HBAR * current / (4 * E_CHARGE * MU_0 * self.ms * self.volume)

    def threshold_current(self, field=0.0):
        """Current (A) at which the torque balances the damping around +z."""
        n_x, n_y, _ = self.demagnetizing_factors
        j = self.alpha * (field + self.h_k + (n_x - n_y) * self.ms / 2)
        return j / self.spin_current(1.0)

    def frequency(self, field=0.0):
        """Frequency (Hz) of small oscillations around +z without current."""
        n_x, n_y, _ = self.demagnetizing_factors
        h = field + self.h_k
        return self.gamma / (2 * np.pi) * np.sqrt(h * (h + (n_x - n_y) * self.ms))


@njit(cache=True)
def _cross(a, b):
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


@njit(cache=True)
def _derivative(m, h_ext, j, h_k, d, alpha, gamma_1):
    """Explicit form of the LLG equation: Lambda = H + alpha J, Delta = J - alpha H."""
    h = (-d[0] * m[0], -d[1] * m[1], h_ext + (h_k - d[2]) * m[2])
    lam = (h[0], h[1], h[2] + alpha * j)
    delta = (-alpha * h[0], -alpha * h[1], j - alpha * h[2])
    a = _cross(m, lam)
    b = _cross(m, _cross(m, delta))
    return (
        gamma_1 * (b[0] - a[0]),
        gamma_1 * (b[1] - a[1]),
        gamma_1 * (b[2] - a[2]),
    )


@njit(cache=True)
def _add(m, k, dt):
    return (m[0] + dt * k[0], m[1] + dt * k[1], m[2] + dt * k[2])


@njit(cache=True)
def _integrate(m, n, dt, h_ext, j, h_k, d, alpha, gamma_1):
    """Fourth-order Runge-Kutta method; |m| = 1 is restored after every time step."""
    out = np.empty((n + 1, 3))
    out[0] = m
    for i in range(n):
        k1 = _derivative(m, h_ext, j, h_k, d, alpha, gamma_1)
        k2 = _derivative(_add(m, k1, dt / 2), h_ext, j, h_k, d, alpha, gamma_1)
        k3 = _derivative(_add(m, k2, dt / 2), h_ext, j, h_k, d, alpha, gamma_1)
        k4 = _derivative(_add(m, k3, dt), h_ext, j, h_k, d, alpha, gamma_1)
        x = m[0] + dt / 6 * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0])
        y = m[1] + dt / 6 * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1])
        z = m[2] + dt / 6 * (k1[2] + 2 * k2[2] + 2 * k3[2] + k4[2])
        r = np.sqrt(x * x + y * y + z * z)
        m = (x / r, y / r, z / r)
        out[i + 1] = m
    return out


def simulate(nanoparticle, m0, field, current, time, dt=1e-12):
    """Integrate the LLG equation from the direction m0.

    field in A/m, current in A, time and dt in s. A positive current pushes m away
    from +z. Returns the times and the vectors m, with shapes (n + 1,) and (n + 1, 3).
    """
    m0 = np.asarray(m0, dtype=float)
    norm = np.linalg.norm(m0)
    if m0.shape != (3,) or norm == 0:
        raise ValueError("m0 must be a nonzero vector of three components")
    if dt <= 0 or time < dt:
        raise ValueError("dt must be positive and not larger than time")
    n = int(round(time / dt))
    m = _integrate(
        tuple(float(x) for x in m0 / norm),
        n,
        float(dt),
        float(field),
        float(nanoparticle.spin_current(current)),
        float(nanoparticle.h_k),
        tuple(float(x) * nanoparticle.ms for x in nanoparticle.demagnetizing_factors),
        float(nanoparticle.alpha),
        float(nanoparticle.gamma / (1 + nanoparticle.alpha**2)),
    )
    return dt * np.arange(n + 1), m


# CrO2 at room temperature. The numbers in brackets are the references of README.md.
CRO2 = Nanoparticle(
    ms=0.603 / MU_0,  # mu_0 M_s = 603 mT [1]
    k1=15e3,  # easy axis along c, [001] [1]
    alpha=0.0023,  # upper bound from ferromagnetic resonance [2]
    g=2.0,  # [1]
    eta=1.0,  # limit of a fully polarized current [3, 4]
    diameter=60e-9,
    thickness=5e-9,
)
