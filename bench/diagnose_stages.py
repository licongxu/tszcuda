#!/usr/bin/env python3
"""Diagnose tszcuda vs hmfast intermediate stages."""
from __future__ import annotations

import os
import sys

import numpy as np

# Run from repo root with PYTHONPATH=hmfast/src
from hmfast.cosmology import Cosmology
from hmfast.halos import HaloModel
from hmfast.halos.mass_definition import MassDefinition, convert_m_delta
from hmfast.halos.profiles import GNFWPressureProfile
from hmfast.tracers import tSZTracer

import mcfit.transforms as mct


def main() -> None:
    cosmo = Cosmology(emulator_set="lcdm:v1")
    hm = HaloModel(cosmology=cosmo)
    profile = GNFWPressureProfile()
    m = np.logspace(10, 15, 64)
    z = np.linspace(0.01, 3.0, 32)
    x = np.asarray(profile.x, float)
    im, iz = 10, 5

    mass_def_500c = MassDefinition(500, "critical")
    c_old = np.asarray(hm.concentration.c_delta(hm, m, z))
    m500c = np.asarray(convert_m_delta(cosmo, m, z, hm.mass_definition, mass_def_500c, c_old))
    r_500c = np.asarray(mass_def_500c.r_delta(cosmo, m500c, z))
    r_delta = np.asarray(hm.mass_definition.r_delta(cosmo, m, z))
    H = np.asarray(cosmo.hubble_parameter(z))

    # GNFW Pe on x grid for one (m,z)
    import jax.numpy as jnp
    r = x[:, None] * r_delta[im, iz] * (1 + z[iz])
    Pe = np.asarray(profile.u_r(hm, jnp.asarray(r), m[im], z[iz])).squeeze()

    Hnk = mct.Hankel(x, nu=0.5, lowring=True)
    integrand = Pe * x**0.5
    k_hm, u_k_hm = Hnk(integrand, extrap=False)

    # Wrong lnxy like old C++ (Delta/pi instead of pi/Delta)
    from mcfit import kernels
    from math import pi, log, exp
    from cmath import phase
    Delta = log(x[-1] / x[0]) / (len(x) - 1)
    MK = kernels.Mellin_BesselJ(0.5)
    lnxy_wrong = Delta / pi * phase(MK(1 + 1j * Delta / pi))
    lnxy_right = Delta / pi * phase(MK(1 + 1j * pi / Delta))
    print("lnxy wrong:", lnxy_wrong, "right:", lnxy_right)

    # Compare k grids
    print("k_hm range", k_hm[0], k_hm[-1], "n=", len(k_hm))
    print("Pe range", Pe.min(), Pe.max())
    print("u_k_hm range", u_k_hm.min(), u_k_hm.max())

    k_nat, ed, u_ell = profile._u_ell_native(hm, jnp.asarray([m[im]]), jnp.asarray([z[iz]]))
    k_nat = np.asarray(k_nat)
    u_ell = np.asarray(u_ell)[:, 0, 0]
    print("u_ell range", u_ell.min(), u_ell.max())

    # Save small slice for C++ test
    out = "/tmp/tszcuda_diag.npz"
    np.savez(
        out,
        x=x,
        Pe=Pe,
        k_hm=k_hm,
        u_k_hm=u_k_hm,
        u_ell=u_ell,
        u_re=np.asarray(Hnk._u.real),
        u_im=np.asarray(Hnk._u.imag),
        y=np.asarray(Hnk.y),
        xfac=np.asarray(Hnk.xfac),
        yfac=np.asarray(Hnk.yfac),
        N=Hnk.N,
        Delta=Delta,
        lnxy_right=lnxy_right,
    )
    print("Wrote", out)


if __name__ == "__main__":
    main()
