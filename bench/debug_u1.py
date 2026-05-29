#!/usr/bin/env python3
"""Debug u1 interpolation: numpy scalar vs JAX-style gather."""
from __future__ import annotations

import argparse

import jax.numpy as jnp
import numpy as np

from hmfast.cosmology import Cosmology
from hmfast.halos import HaloModel
from hmfast.tracers import tSZTracer


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    args = p.parse_args()
    d = np.load(args.data)
    m, z, ell = d["m"], d["z"], d["ell"]
    cosmo = Cosmology(emulator_set="lcdm:v1")
    hm = HaloModel(cosmology=cosmo)
    tsz = tSZTracer()
    k_nat, ed, u_ell = tsz.profile._u_ell_native(
        hm, jnp.asarray(m), jnp.asarray(z)
    )
    k_nat = np.asarray(k_nat)
    ed = np.asarray(ed)
    u_ell = np.asarray(u_ell)
    nm, nz = len(m), len(z)
    iz, ie = 0, 0
    k1z = float(np.asarray(tsz.kernel(cosmo, z))[iz])
    un1 = np.transpose(u_ell, (2, 1, 0))[iz]  # (Nm, Nk)

    # hmfast ed
    q_ed = ell[ie] / ed[:, iz]
    idx_ed = np.clip(np.searchsorted(k_nat, q_ed, side="right") - 1, 0, len(k_nat) - 2)
    u1_ed = np.empty(nm)
    for im in range(nm):
        t = (q_ed[im] - k_nat[idx_ed[im]]) / (k_nat[idx_ed[im] + 1] - k_nat[idx_ed[im]])
        u1_ed[im] = (un1[im, idx_ed[im]] * (1 - t) + un1[im, idx_ed[im] + 1] * t) * k1z

    # tszcuda-style: ell_delta from exported r_delta/d_a
    inv_b = 1.0 / np.cbrt(d["B"])
    q_exp = ell[ie] / (d["d_a"][iz] / (d["r_delta"][:, iz] * inv_b))
    idx_exp = np.clip(np.searchsorted(k_nat, q_exp, side="right") - 1, 0, len(k_nat) - 2)
    u1_exp = np.empty(nm)
    for im in range(nm):
        t = (q_exp[im] - k_nat[idx_exp[im]]) / (k_nat[idx_exp[im] + 1] - k_nat[idx_exp[im]])
        u1_exp[im] = (un1[im, idx_exp[im]] * (1 - t) + un1[im, idx_exp[im] + 1] * t) * k1z

    # pk_grids-style flat u_ell batch index
    batch = u_ell.reshape(len(k_nat), -1)
    u1_batch = np.empty(nm)
    for im in range(nm):
        mz = im * nz + iz
        t = (q_ed[im] - k_nat[idx_ed[im]]) / (k_nat[idx_ed[im] + 1] - k_nat[idx_ed[im]])
        u1_batch[im] = (batch[idx_ed[im], mz] * (1 - t) + batch[idx_ed[im] + 1, mz] * t) * k1z

    # broken vectorized (compare_pk replica style)
    q1 = ell[None, :] / ed[:, iz][:, None]
    idx1 = np.clip(np.searchsorted(k_nat, q1, side="right") - 1, 0, len(k_nat) - 2)
    x0 = k_nat[idx1]
    frac1 = (q1 - x0) / (k_nat[idx1 + 1] - x0)
    im_idx = np.arange(nm)[:, None]
    u1_vec = un1[im_idx, idx1] * (1 - frac1) + un1[im_idx, idx1 + 1] * frac1
    u1_vec = u1_vec[:, ie] * k1z

    def rel(a, b):
        return np.max(np.abs(a - b) / np.maximum(np.abs(b), 1e-30))

    print("q ed vs exported max rel:", rel(q_ed, q_exp))
    print("idx ed vs exported match:", np.all(idx_ed == idx_exp))
    print("u1 ed vs batch max rel:", rel(u1_ed, u1_batch))
    print("u1 ed vs exported-q max rel:", rel(u1_ed, u1_exp))
    print("u1 ed vs vectorized max rel:", rel(u1_ed, u1_vec))
    print("u1 ed[:3]:", u1_ed[:3])
    print("u1 vec[:3]:", u1_vec[:3])


if __name__ == "__main__":
    main()
