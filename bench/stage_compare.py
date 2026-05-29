#!/usr/bin/env python3
"""Pinpoint which pipeline stage differs from hmfast."""
from __future__ import annotations

import argparse
import sys

import jax.numpy as jnp
import numpy as np

from hmfast.cosmology import Cosmology
from hmfast.halos import HaloModel
from hmfast.halos.profiles import GNFWPressureProfile
from hmfast.tracers import tSZTracer

import mcfit.transforms as mct


def rel(a, b):
    d = np.maximum(np.abs(b), 1e-30)
    return np.abs(a - b) / d


def gnfw_pe(x, z, r_delta, r_500c, m500c, H, H0, P0, c500, alpha, beta, gamma, B):
    nm, nz = r_delta.shape
    nx = len(x)
    pe = np.zeros((nx, nm, nz), dtype=np.float64)
    h = H0 / 100.0
    for iz in range(nz):
        for im in range(nm):
            rd = r_delta[im, iz]
            r500 = r_500c[im, iz]
            m5 = m500c[im, iz]
            zi = z[iz]
            Hz = H[iz]
            m500_tilde = m5 * h / B
            P_500c = (
                1.65 * (h / 0.7) ** 2 * (Hz / H0) ** (8 / 3)
                * (m500_tilde / (0.7 * 3.0e14)) ** (2 / 3 + 0.12)
                * (0.7 / h) ** 1.5
            )
            for ix in range(nx):
                r_comoving = x[ix] * rd * (1.0 + zi)
                x500 = r_comoving / ((1.0 + zi) * r500)
                sx = c500 * x500
                pe[ix, im, iz] = (
                    P_500c * P0 * sx ** (-gamma)
                    * (1.0 + sx ** alpha) ** ((gamma - beta) / alpha)
                )
    return pe


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    args = p.parse_args()
    d = np.load(args.data)
    x = d["x"]
    m = d["m"]
    z = d["z"]

    cosmo = Cosmology(emulator_set="lcdm:v1")
    hm = HaloModel(cosmology=cosmo)
    profile = GNFWPressureProfile()
    tsz = tSZTracer(profile=profile)

    k_nat, ed, u_ell_hm = profile._u_ell_native(hm, jnp.asarray(m), jnp.asarray(z))
    k_nat = np.asarray(k_nat)
    ed = np.asarray(ed)
    u_ell_hm = np.asarray(u_ell_hm)

    pe = gnfw_pe(
        x, z, d["r_delta"], d["r_500c"], d["m500c"], d["H"], d["H0"],
        d["P0"], d["c500"], d["alpha"], d["beta"], d["gamma"], d["B"],
    )
    h = mct.Hankel(x, nu=0.5, lowring=True)
    nm, nz = len(m), len(z)
    u_k_ours = np.zeros((len(x), nm, nz))
    for im in range(nm):
        for iz in range(nz):
            integrand = pe[:, im, iz] * np.sqrt(x)
            _, uk = h(integrand, extrap=False)
            u_k_ours[:, im, iz] = uk

    mpc = 3.085677581282e22
    B = float(d["B"])
    u_ell_ours = np.zeros_like(u_ell_hm)
    for im in range(nm):
        for iz in range(nz):
            rd = d["r_delta"][im, iz] / np.cbrt(B)
            ell_d = d["d_a"][iz] / rd
            pref = (1 + z[iz]) * 4 * np.pi * rd * mpc / ell_d ** 2
            u_ell_ours[:, im, iz] = pref * u_k_ours[:, im, iz] * np.sqrt(np.pi / (2 * k_nat))

    print("=== u_ell vs hmfast _u_ell_native ===")
    r = rel(u_ell_ours, u_ell_hm)
    print(f"max_rel={r.max():.6e} mean_rel={r.mean():.6e} ratio={u_ell_ours.mean()/u_ell_hm.mean():.8f}")

    print("\n=== k_native grid ===")
    print(f"max |dk/k| = {rel(k_nat, d['fft_k']).max():.6e}")

    # cl using hmfast u_ell but our trapz integrator
    from validate_cpu import cl_integrate  # noqa: WPS433

    batch_u = u_ell_hm.reshape(len(k_nat), -1)
    cl1h_hm_u, cl2h_hm_u = cl_integrate(d, batch_u, k_nat)
    print("\n=== C_l using hmfast u_ell + our integrator ===")
    print("cl1h:", rel(cl1h_hm_u, d["cl1h_ref"]).max())
    print("cl2h:", rel(cl2h_hm_u, d["cl2h_ref"]).max())

    cl1h_ours, cl2h_ours = cl_integrate(d, u_ell_ours.reshape(len(k_nat), -1), k_nat)
    print("\n=== C_l using our u_ell + our integrator ===")
    print("cl1h:", rel(cl1h_ours, d["cl1h_ref"]).max())
    print("cl2h:", rel(cl2h_ours, d["cl2h_ref"]).max())

    # full hmfast cl
    ell = jnp.asarray(d["ell"])
    cl1h, cl2h = hm.cl_1h(tsz, tsz, l=ell, m=jnp.asarray(m), z=jnp.asarray(z)), hm.cl_2h(
        tsz, tsz, l=ell, m=jnp.asarray(m), z=jnp.asarray(z)
    )
    cl1h, cl2h = np.asarray(cl1h), np.asarray(cl2h)
    print("\n=== hmfast cl direct (non-jit) ===")
    print("cl1h max_rel vs ref:", rel(cl1h, d["cl1h_ref"]).max())
    print("cl2h max_rel vs ref:", rel(cl2h, d["cl2h_ref"]).max())


if __name__ == "__main__":
    main()
