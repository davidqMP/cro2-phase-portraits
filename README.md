# Phase portraits of a CrO₂ macrospin

How a spin-polarized current and a magnetic field move the magnetization of a
chromium dioxide (CrO₂) nanoparticle, drawn as trajectories on the unit sphere.

![Six phase portraits of the CrO2 macrospin](phase_portraits.png)

There is one trajectory per sphere. The gray point is its start and the black arrow
points to its end. The shaded circle is the *yz* plane of the nanoparticle, and *z* is
the easy axis. In (c), (d) and (e) only the final orbit is drawn.

| | Current | Field | What the magnetization does |
|---|---|---|---|
| (a) | 400 µA | 0 | The current alone reverses it from +*z* to −*z*. |
| (b) | −600 µA | 125 mT | Current and field both favor +*z*, and it reverses from −*z* to +*z*. |
| (c) | 40 µA | 125 mT | In-plane precession (IPP state): the orbit turns around *z* and crosses the *yz* plane. |
| (d) | 80 µA | 125 mT | Out-of-plane precession (OPP state): the orbit stays on one side of the *yz* plane. |
| (e) | 150 µA | 125 mT | The same OPP state with a smaller orbit. |
| (f) | 800 µA | 125 mT | Canted state (CS): it stops in a direction tilted out of the *yz* plane. |

In (d), (e) and (f), the initial direction decides on which side of the *yz* plane the
magnetization ends.

## Why CrO₂

CrO₂ is a half-metal: its spin polarization at the Fermi level is about 95% at room
temperature [3]. Its damping is also very low, $\alpha \leq 0.0023$ [2]. Both properties help a
current to move the magnetization, because the current needed is proportional to the
damping and inversely proportional to the efficiency of the spin transfer.

## Model

The analyzer of a spin valve (polarizer, spacer, analyzer) is idealized as one
nanoparticle, and the nanoparticle as one macrospin: a single vector **M** of fixed
length $M_s$. The model is semiclassical: **M** follows a
classical equation of motion, while its length, its gyromagnetic ratio and the spin
$\hbar/2$ of each electron are quantum quantities that enter as known numbers.

**M** obeys the Landau–Lifshitz–Gilbert equation with the spin-transfer torque:

```math
\frac{d\mathbf{M}}{dt} = -\gamma\,\mathbf{M}\times\mathbf{H} + \frac{\gamma}{M_s}\,\mathbf{M}\times(\mathbf{M}\times\mathbf{J}) + \frac{\alpha}{M_s}\,\mathbf{M}\times\frac{d\mathbf{M}}{dt}
```

- **H** is the sum of three fields: the external field along *z*, the anisotropy field
  $H_k m_z$ along *z*, and the demagnetizing field $-M_s(N_x m_x, N_y m_y, N_z m_z)$.
- **J** is the spin-current vector, parallel to *z* and with units of field:
  $J = \eta\hbar I/(4e\mu_0 M_s V)$, where $I$ is the current, $V$ the volume of the
  nanoparticle and $\eta$ the efficiency of the spin transfer [4]. A positive current
  pushes **M** away from +*z*.

The code integrates the explicit form of the equation for $\mathbf{m} = \mathbf{M}/M_s$
with the fourth-order Runge–Kutta method, and restores the length of **m** after every
time step.

The precession around +*z* starts when the torque of the current balances the
damping [5]:

```math
J = \alpha\left(H_{\mathrm{ext}} + H_k + \frac{(N_x - N_y)M_s}{2}\right)
```

This gives 26.8 µA without field and 38.7 µA (1.4 MA/cm²) at 125 mT. The simulations
give the same values.

## Parameters

| Quantity | Value | Origin |
|---|---|---|
| Saturation magnetization, $\mu_0 M_s$ | 603 mT | [1] |
| Anisotropy constant, $K_1$ (easy axis *c*) | 15 kJ/m³, so $\mu_0 H_k$ = 62.5 mT | [1] |
| $g$ factor | 2 | [1] |
| Damping, $\alpha$ | 0.0023 | upper bound at room temperature [2] |
| Efficiency of the spin transfer, $\eta$ | 1 | fully polarized current near the easy axis in Slonczewski's model [4] |
| Nanoparticle | disc of 60 nm × 5 nm | chosen; $N_x$ = 0.821, $N_y$ = $N_z$ = 0.090 |

The disc is circular, so the easy axis comes only from the crystal and not from the
shape.

## Use

```bash
pip install -r requirements.txt
python phase_portraits.py                              # the figure above
python phase_portraits.py --field 125 --current 1000   # one portrait (mT, µA)
pytest                                                 # checks of the model
```

```python
from macrospin import CRO2, MU_0, simulate

t, m = simulate(CRO2, m0=(0, 0.3, 1), field=0.125 / MU_0, current=80e-6, time=60e-9)
```

`t` is in seconds, and each row of `m` holds $m_x$, $m_y$ and $m_z$. For another
material with a uniaxial easy axis, create a `Nanoparticle` with its own values.

## Checks

`pytest` compares the code with formulas or independent calculations:

- the explicit equation with the implicit one, solved as a linear system;
- the length of **m**, and the energy without damping and current, which must not change;
- the numerical error, which must fall as the fourth power of the time step;
- the demagnetizing factors with a numerical integral;
- the frequency of small oscillations and the threshold current with their formulas;
- the final state of the portraits.

## Limits

- One uniform vector: there are no domains, spin waves or other micromagnetic effects.
- There is no thermal field. The energy barrier between +*z* and −*z* is
  $K_1 V \approx 51 k_B T$ at 300 K.
- $\eta$ is constant. In a real device it depends on the angle and on the interfaces, so
  the currents are an ideal estimate. Heating is not included.
- $K_1$ belongs to a film of 300 nm. Very thin films on TiO₂ are strained and their easy
  axis can change [6]; here the disc is taken as unstrained.
- The results have not been compared with measurements of a CrO₂ device.

## References

1. G. M. Müller, M. Münzenberg, G.-X. Miao, A. Gupta. *Phys. Rev. B* **77**, 020412 (2008). [doi:10.1103/PhysRevB.77.020412](https://doi.org/10.1103/PhysRevB.77.020412)
2. P. Lubitz, M. Rubinstein, M. S. Osofsky, B. E. Nadgorny, R. J. Soulen, K. M. Bussmann, A. Gupta. *J. Appl. Phys.* **89**, 6695 (2001). [doi:10.1063/1.1362636](https://doi.org/10.1063/1.1362636)
3. Yu. S. Dedkov, M. Fonine, C. König, U. Rüdiger, G. Güntherodt, S. Senz, D. Hesse. *Appl. Phys. Lett.* **80**, 4181 (2002). [doi:10.1063/1.1482142](https://doi.org/10.1063/1.1482142)
4. J. C. Slonczewski. *J. Magn. Magn. Mater.* **159**, L1 (1996). [doi:10.1016/0304-8853(96)00062-5](https://doi.org/10.1016/0304-8853(96)00062-5)
5. D. C. Ralph, M. D. Stiles. *J. Magn. Magn. Mater.* **320**, 1190 (2008). [doi:10.1016/j.jmmm.2007.12.019](https://doi.org/10.1016/j.jmmm.2007.12.019)
6. B. Z. Rameev, A. Gupta, G.-X. Miao, G. Xiao, F. Yıldız, L. R. Tagirov, B. Aktaş. *Phys. Status Solidi A* **201**, 3350 (2004). [doi:10.1002/pssa.200405521](https://doi.org/10.1002/pssa.200405521)

## License

MIT. Copyright (c) 2026 Luis David Morocho Pogo.
