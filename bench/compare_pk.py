#!/usr/bin/env python3
"""Compare per-z P_y grid vs hmfast _cl_*_pressure_fast."""
from __future__ import annotations

import argparse
import sys

import jax.numpy as jnp
import numpy as np

from hmfast.cosmology import Cosmology
from hmfast.halos import HaloModel
from hmfast.halos.profiles import GNFWPressureProfile
from hmfast.tracers import tSZTracer

HERE = __import__("pathlib").Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from validate_cpu import cl_integrate  # noqa: E402


def pk_grids(data, u_ell, k_native, k_damp=0.0):
    """Return pk1h_z, pk2h_z without z integration."""
    ell = data["ell"]
    z = data["z"]
    m = data["m"]
    nm, nz = len(m), len(z)
    B = float(data["B"])
    H0 = float(data["H0"])
    h = H0 / 100.0
    inv_b = 1.0 / np.cbrt(B)
    nell = len(ell)
    nk = len(k_native)
    pk1h_z = np.zeros((nz, nell))
    pk2h_z = np.zeros((nz, nell))

    for iz in range(nz):
        da = data["d_a"][iz]
        zi = z[iz]
        chi = da * (1.0 + zi)
        k1z = data["kernel"][iz]
        for ie, ell_val in enumerate(ell):
            pk1h = 0.0
            I1 = 0.0
            u_min = 0.0
            for im in range(nm):
                mz = im * nz + iz
                ell_delta = da / (data["r_delta"][im, iz] * inv_b)
                q = ell_val / ell_delta
                idx = np.searchsorted(k_native, q, side="right") - 1
                idx = np.clip(idx, 0, nk - 2)
                t = (q - k_native[idx]) / (k_native[idx + 1] - k_native[idx])
                u1 = (u_ell[idx, mz] * (1 - t) + u_ell[idx + 1, mz] * t) * k1z
                if im == 0:
                    u_min = u1
                tw = data["logm_w"][im] * data["dndlnm"][im, iz]
                pk1h += u1 * u1 * tw
                I1 += u1 * tw * data["bias"][im, iz]
            pk1h += data["n_min"][iz] * u_min * u_min
            I1 += data["b1_min"][iz] * data["n_min"][iz] * u_min
            ki = (ell_val + 0.5) / chi
            damp = 1.0 if k_damp <= 0 else 1.0 - np.exp(-(ki / k_damp) ** 2)
            pk1h_z[iz, ie] = pk1h * damp
            plin = np.interp(h * ki, data["pk_k_h"], data["pk_lin"][iz]) * h ** 6
            pk2h_z[iz, ie] = plin * I1 * I1
    return pk1h_z, pk2h_z


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    args = p.parse_args()
    d = np.load(args.data)
    m, z, ell = d["m"], d["z"], d["ell"]

    cosmo = Cosmology(emulator_set="lcdm:v1")
    hm = HaloModel(cosmology=cosmo)
    tsz = tSZTracer(profile=GNFWPressureProfile())
    k1 = tsz.kernel(cosmo, z)
    k2 = k1

    k_nat, ed, u_ell = tsz.profile._u_ell_native(hm, jnp.asarray(m), jnp.asarray(z))
    k_nat = np.asarray(k_nat)
    u_ell = np.asarray(u_ell)
    batch = u_ell.reshape(len(k_nat), -1)

    pk1_hm = np.asarray(
        hm._cl_1h_pressure_fast(tsz, tsz, jnp.asarray(ell), jnp.asarray(m), jnp.asarray(z),
                                k_damp=0.0, kernel1=k1, kernel2=k2)
    )
    pk2_hm = np.asarray(
        hm._cl_2h_pressure_fast(tsz, tsz, jnp.asarray(ell), jnp.asarray(m), jnp.asarray(z),
                                kernel1=k1, kernel2=k2)
    )
    pk1_ours, pk2_ours = pk_grids(d, batch, k_nat, k_damp=0.0)

    def stat(a, b):
        r = np.abs(a - b) / np.maximum(np.abs(b), 1e-30)
        return r.max(), r.mean()

    # Exact numpy replica of hmfast _one_z for cl1h
    u_ell_t = np.transpose(u_ell, (2, 1, 0))  # (Nz, Nm, Nk)
    ed_t = ed.T  # (Nz, Nm)
    logm = np.log(m)
    dm = np.diff(logm)
    w = np.concatenate([[dm[0]], 0.5 * (dm[:-1] + dm[1:]), [dm[-1]]])
    tw_t = (d["dndlnm"] * w[:, None]).T  # (Nz, Nm)
    pk1_rep = np.zeros((len(z), len(ell)))
    im_idx = np.arange(len(m))[:, None]
    for iz in range(len(z)):
        un1 = u_ell_t[iz]
        q1 = ell[None, :] / ed_t[iz][:, None]
        idx1 = np.clip(np.searchsorted(k_nat, q1, side="right") - 1, 0, len(k_nat) - 2)
        x0 = k_nat[idx1]
        frac1 = (q1 - x0) / (k_nat[idx1 + 1] - x0)
        u1 = un1[im_idx, idx1] * (1 - frac1) + un1[im_idx, idx1 + 1] * frac1
        u1 = u1 * d["kernel"][iz]
        uk_sq = u1 * u1
        pk_y = np.sum(uk_sq * tw_t[iz][:, None], axis=0)
        pk_y += d["n_min"][iz] * uk_sq[0, :]
        pk1_rep[iz] = pk_y

    print("pk1 replica hmfast-style vs hmfast:", stat(pk1_rep, pk1_hm))
    print("pk1 ours vs replica:", stat(pk1_ours, pk1_rep))

    print("pk1h_z vs hmfast _cl_1h_pressure_fast:")
    print(" ", stat(pk1_ours, pk1_hm))
    print("pk2h_z vs hmfast _cl_2h_pressure_fast:")
    print(" ", stat(pk2_ours, pk2_hm))

    cl1h_hm = np.trapezoid(pk1_hm * d["comov_vol"][:, None], x=z, axis=0)
    cl2h_hm = np.trapezoid(pk2_hm * d["comov_vol"][:, None], x=z, axis=0)
    cl1h_ours, cl2h_ours = cl_integrate(d, batch, k_nat, k_damp=0.0)
    print("cl1h ours vs hmfast pk grid:", stat(cl1h_ours, cl1h_hm))
    print("cl1h ref vs hmfast pk grid:", stat(d["cl1h_ref"], cl1h_hm))


if __name__ == "__main__":
    main()
