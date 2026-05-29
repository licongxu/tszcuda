#!/usr/bin/env python3
"""CPU numpy reimplementation of tszcuda pipeline to isolate remaining error."""
from __future__ import annotations

import argparse

import mcfit.transforms as mct
import numpy as np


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


def hankel_mcfit(x, pe, fft_tables):
    """Match tszcuda fftlog after padding fix."""
    h = mct.Hankel(x, nu=0.5, lowring=True)
    nm, nz = pe.shape[1], pe.shape[2]
    batch = nm * nz
    u_k = np.zeros((len(x), batch), dtype=np.float64)
    integrand = pe * np.sqrt(x)[:, None, None]
    for b in range(batch):
        im = b // nz
        iz = b % nz
        _, uk = h(integrand[:, im, iz], extrap=False)
        u_k[:, b] = uk
    return h.y, u_k


def u_ell_native(k_native, u_k, r_delta, d_a, z, B, nm, nz):
    nk = len(k_native)
    batch = nm * nz
    mpc_over_m = 3.085677581282e22
    u_ell = np.zeros((nk, batch), dtype=np.float64)
    for b in range(batch):
        im = b // nz
        iz = b % nz
        rd = r_delta[im, iz] / np.cbrt(B)
        ell_delta = d_a[iz] / rd
        pref = (1.0 + z[iz]) * 4 * np.pi * rd * mpc_over_m / (ell_delta ** 2)
        for ik in range(nk):
            u_ell[ik, b] = pref * u_k[ik, b] * np.sqrt(np.pi / (2 * k_native[ik]))
    return u_ell


def interp_mcfit(q, k_native, u_col):
    """hmfast searchsorted(side='right')-1, clip [0,n-2], linear."""
    n = len(k_native)
    idx = np.searchsorted(k_native, q, side="right") - 1
    idx = np.clip(idx, 0, n - 2)
    t = (q - k_native[idx]) / (k_native[idx + 1] - k_native[idx])
    return u_col[idx] * (1 - t) + u_col[idx + 1] * t


def cl_integrate(data, u_ell, k_native, k_damp=0.0, hm_consistency=1):
    ell = data["ell"]
    z = data["z"]
    m = data["m"]
    nm, nz = len(m), len(z)
    B = float(data["B"])
    H0 = float(data["H0"])
    h = H0 / 100.0
    inv_b = 1.0 / np.cbrt(B)
    d_a = data["d_a"]
    r_delta = data["r_delta"]
    kernel = data["kernel"]
    logm_w = data["logm_w"]
    dndlnm = data["dndlnm"]
    bias = data["bias"]
    n_min = data["n_min"]
    b1_min = data["b1_min"]
    pk_k_h = data["pk_k_h"]
    pk_lin = data["pk_lin"]
    comov = data["comov_vol"]

    nell = len(ell)
    nk = len(k_native)
    batch = nm * nz
    pk1h_z = np.zeros((nz, nell))
    pk2h_z = np.zeros((nz, nell))

    for iz in range(nz):
        da = d_a[iz]
        zi = z[iz]
        chi = da * (1.0 + zi)
        k1z = kernel[iz]
        for ie, ell_val in enumerate(ell):
            pk1h = 0.0
            I1 = 0.0
            u_min = 0.0
            for im in range(nm):
                mz = im * nz + iz
                ell_delta = da / (r_delta[im, iz] * inv_b)
                q = ell_val / ell_delta
                u1 = interp_mcfit(q, k_native, u_ell[:, mz]) * k1z
                if im == 0:
                    u_min = u1
                tw = logm_w[im] * dndlnm[im, iz]
                pk1h += u1 * u1 * tw
                I1 += u1 * tw * bias[im, iz]
            if hm_consistency:
                pk1h += n_min[iz] * u_min * u_min
                I1 += b1_min[iz] * n_min[iz] * u_min
            ki = (ell_val + 0.5) / chi
            damping = 1.0
            if k_damp > 0.0:
                damping = 1.0 - np.exp(-(ki / k_damp) ** 2)
            pk1h_z[iz, ie] = pk1h * damping
            plin = np.interp(h * ki, pk_k_h, pk_lin[iz]) * h ** 6
            pk2h_z[iz, ie] = plin * I1 * I1

    cl1h = np.trapezoid(pk1h_z * comov[:, None], x=z, axis=0)
    cl2h = np.trapezoid(pk2h_z * comov[:, None], x=z, axis=0)
    return cl1h, cl2h


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    args = p.parse_args()
    d = np.load(args.data)
    x = d["x"]
    pe = gnfw_pe(
        x, d["z"], d["r_delta"], d["r_500c"], d["m500c"], d["H"], d["H0"],
        d["P0"], d["c500"], d["alpha"], d["beta"], d["gamma"], d["B"],
    )
    k_native, u_k = hankel_mcfit(x, pe, d)
    u_ell = u_ell_native(k_native, u_k, d["r_delta"], d["d_a"], d["z"], d["B"], len(d["m"]), len(d["z"]))
    cl1h, cl2h = cl_integrate(d, u_ell, k_native)
    ref1, ref2 = d["cl1h_ref"], d["cl2h_ref"]

    def stats(a, b):
        r = np.abs(a - b) / np.maximum(np.abs(b), 1e-30)
        print(f"  max_rel={r.max():.6e} mean_rel={r.mean():.6e} ratio={a.mean()/b.mean():.8f}")

    print("CPU pipeline vs hmfast ref:")
    print("cl1h:"); stats(cl1h, ref1)
    print("cl2h:"); stats(cl2h, ref2)
    print("cl_tot:"); stats(cl1h + cl2h, ref1 + ref2)


if __name__ == "__main__":
    main()
