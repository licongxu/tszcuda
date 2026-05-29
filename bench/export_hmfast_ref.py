#!/usr/bin/env python3
"""Export hmfast tSZ benchmark grids/tables and compute reference C_l."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from hmfast.cosmology import Cosmology
from hmfast.halos import HaloModel
from hmfast.halos.mass_definition import MassDefinition, convert_m_delta
from hmfast.halos.profiles import GNFWPressureProfile
from hmfast.tracers import tSZTracer


import mcfit.transforms as mct


ELL = (10.0, 10000.0, 50)
M = (10.0, 15.0, 64)
Z = (0.01, 3.0, 32)


def logm_weights(m: np.ndarray) -> np.ndarray:
    logm = np.log(m)
    dm = np.diff(logm)
    return np.concatenate([[dm[0]], 0.5 * (dm[:-1] + dm[1:]), [dm[-1]]])


def _jax_to_np(x) -> np.ndarray:
    return np.asarray(jax.device_get(x), dtype=np.float64)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True, help="Output .npz path")
    args = p.parse_args()

    cosmo = Cosmology(emulator_set="lcdm:v1")
    hm = HaloModel(cosmology=cosmo)
    profile = GNFWPressureProfile()
    tsz = tSZTracer(profile=profile)

    m = np.asarray(jnp.logspace(M[0], M[1], M[2]), dtype=np.float64)
    z = np.asarray(jnp.linspace(Z[0], Z[1], Z[2]), dtype=np.float64)
    ell = np.asarray(jnp.logspace(np.log10(ELL[0]), np.log10(ELL[1]), ELL[2]), dtype=np.float64)
    x = np.asarray(profile.x, dtype=np.float64)
    m_j = jnp.asarray(m)
    z_j = jnp.asarray(z)
    ell_j = jnp.asarray(ell)

    @jax.jit
    def export_hm_tables(hm, tsz, cosmo, m, z):
        dndlnm = hm.halo_mass_function.halo_mass_function(hm, m, z)
        bias = hm.halo_bias.halo_bias(hm, m, z)
        n_min, b1_min, _ = hm._counter_terms(m, z)
        kernel = tsz.kernel(cosmo, z)
        logm = jnp.log(m)
        dm = jnp.diff(logm)
        logm_w = jnp.concatenate([jnp.array([dm[0]]), dm[:-1] + dm[1:], jnp.array([dm[-1]])]) * 0.5
        return dndlnm, bias, n_min, b1_min, kernel, logm_w

    dndlnm, bias, n_min, b1_min, kernel, logm_w = export_hm_tables(hm, tsz, cosmo, m_j, z_j)
    dndlnm = _jax_to_np(dndlnm)
    bias = _jax_to_np(bias)
    n_min = _jax_to_np(n_min)
    b1_min = _jax_to_np(b1_min)
    kernel = _jax_to_np(kernel)
    logm_w = _jax_to_np(logm_w)

    _, ell_delta, _ = profile._u_ell_native(hm, m_j, z_j)
    ell_delta = _jax_to_np(ell_delta)

    comov_vol = np.asarray(cosmo.comoving_volume_element(z))
    d_a = np.asarray(cosmo.angular_diameter_distance(z))
    H = np.asarray(cosmo.hubble_parameter(z))
    r_delta = np.asarray(hm.mass_definition.r_delta(cosmo, m, z))

    mass_def_500c = MassDefinition(500, "critical")
    c_old = np.asarray(hm.concentration.c_delta(hm, m, z))
    m500c = np.asarray(convert_m_delta(cosmo, m, z, hm.mass_definition, mass_def_500c, c_old))
    r_500c = np.asarray(mass_def_500c.r_delta(cosmo, m500c, z))

    pk_k, pk0 = cosmo.pk(0.0, linear=True)
    pk_k_h = np.asarray(pk_k, dtype=np.float64)
    pk_lin = np.stack(
        [np.asarray(cosmo.pk(float(zi), linear=True)[1], dtype=np.float64) for zi in z],
        axis=0,
    )

    @jax.jit
    def hm_cl(hm, tsz, ell, m, z):
        cl1h = hm.cl_1h(tsz, tsz, l=ell, m=m, z=z, k_damp=0.0)
        cl2h = hm.cl_2h(tsz, tsz, l=ell, m=m, z=z)
        return cl1h, cl2h

    cl1h_ref, cl2h_ref = hm_cl(hm, tsz, ell_j, m_j, z_j)
    cl1h_ref = np.asarray(cl1h_ref)
    cl2h_ref = np.asarray(cl2h_ref)

    # Exact mcfit FFTLog Hankel setup used by GNFWPressureProfile (nu=0.5, lowring=True).
    hankel = mct.Hankel(x, nu=0.5, lowring=True)
    fft_n = int(hankel.N)
    fft_n_half = fft_n // 2 + 1

    np.savez(
        args.out,
        x=x,
        m=m,
        z=z,
        ell=ell,
        logm_w=logm_w,
        dndlnm=dndlnm,
        bias=bias,
        n_min=n_min,
        b1_min=b1_min,
        kernel=kernel,
        comov_vol=comov_vol,
        d_a=d_a,
        H=H,
        H0=float(cosmo.H0),
        r_delta=r_delta,
        m500c=m500c,
        r_500c=r_500c,
        ell_delta=ell_delta,
        pk_k_h=pk_k_h,
        pk_lin=pk_lin,
        cl1h_ref=cl1h_ref,
        cl2h_ref=cl2h_ref,
        fft_n=fft_n,
        fft_n_half=fft_n_half,
        fft_k=np.asarray(hankel.y, dtype=np.float64),
        fft_xfac=np.asarray(hankel.xfac, dtype=np.float64),
        fft_yfac=np.asarray(hankel.yfac, dtype=np.float64),
        fft_u_re=np.asarray(hankel._u.real, dtype=np.float64),
        fft_u_im=np.asarray(hankel._u.imag, dtype=np.float64),
        P0=profile.P0,
        c500=profile.c500,
        alpha=profile.alpha,
        beta=profile.beta,
        gamma=profile.gamma,
        B=profile.B,
    )
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
