#!/usr/bin/env python3
"""Replicate hmfast _cl_1h_pressure_fast in JAX and compare to numpy/C++ path."""
from __future__ import annotations

import argparse
import sys

import jax
import jax.numpy as jnp
import numpy as np

from hmfast.cosmology import Cosmology
from hmfast.halos import HaloModel
from hmfast.tracers import tSZTracer

HERE = __import__("pathlib").Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from compare_pk import pk_grids  # noqa: E402


@jax.jit
def pk1_jax_manual(hm, tsz, ell, m, z, kernel1, kernel2, k_damp):
    is_same_tracer = True
    k_nat1, ed1, u_ell1 = tsz.profile._u_ell_native(hm, m, z)
    logm = jnp.log(m)
    dm = jnp.diff(logm)
    w = jnp.concatenate([jnp.array([dm[0]]), dm[:-1] + dm[1:], jnp.array([dm[-1]])]) * 0.5
    dndlnm = hm.halo_mass_function.halo_mass_function(hm, m, z)
    total_weights = dndlnm * w[:, None]
    n_min, _, _ = hm._counter_terms(m, z)
    d_A = hm.cosmology.angular_diameter_distance(z)
    chi = d_A * (1 + z)
    mask = k_damp > 0
    Nk_nat = k_nat1.shape[0]
    u_ell1_t = jnp.transpose(u_ell1, (2, 1, 0))
    ed1_t = ed1.T
    total_weights_t = total_weights.T

    def _one_z(un1, ed1_z, tw, k1z, k2z, n_min_z, chi_z):
        q1 = ell[None, :] / ed1_z[:, None]
        idx1 = jnp.clip(jnp.searchsorted(k_nat1, q1, side="right") - 1, 0, Nk_nat - 2)
        x0 = k_nat1[idx1]
        frac1 = (q1 - x0) / (k_nat1[idx1 + 1] - x0)

        def _gather(ui, idx_m, frac_m):
            return ui[idx_m] * (1 - frac_m) + ui[idx_m + 1] * frac_m

        u1 = jax.vmap(_gather)(un1, idx1, frac1) * k1z
        u2 = u1
        uk_sq = u1 * u2
        pk_y = jnp.sum(uk_sq * tw[:, None], axis=0)
        pk_y = pk_y + hm.hm_consistency * n_min_z * uk_sq[0, :]
        ki = (ell + 0.5) / chi_z
        damping = jnp.where(mask, 1.0 - jnp.exp(-(ki / jnp.where(mask, k_damp, 1.0)) ** 2), 1.0)
        return pk_y * damping

    return jax.vmap(_one_z)(u_ell1_t, ed1_t, total_weights_t, kernel1, kernel2, n_min, chi)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    args = p.parse_args()
    d = np.load(args.data)
    m, z, ell = d["m"], d["z"], d["ell"]

    cosmo = Cosmology(emulator_set="lcdm:v1")
    hm = HaloModel(cosmology=cosmo)
    tsz = tSZTracer()
    k1 = tsz.kernel(cosmo, z)

    ell_j, m_j, z_j = jnp.asarray(ell), jnp.asarray(m), jnp.asarray(z)
    pk_hm = np.asarray(
        hm._cl_1h_pressure_fast(tsz, tsz, ell_j, m_j, z_j, k_damp=0.0, kernel1=k1, kernel2=k1)
    )
    pk_jax = np.asarray(pk1_jax_manual(hm, tsz, ell_j, m_j, z_j, k1, k1, 0.0))

    k_nat, ed, u_ell = tsz.profile._u_ell_native(hm, m_j, z_j)
    batch = np.asarray(u_ell).reshape(len(k_nat), -1)
    pk_np, _ = pk_grids(d, batch, np.asarray(k_nat), k_damp=0.0)

    def mx(a, b):
        r = np.abs(a - b) / np.maximum(np.abs(b), 1e-30)
        return float(r.max()), float(r.mean())

    print("jax manual vs hmfast _cl_1h_pressure_fast:", mx(pk_jax, pk_hm))
    print("numpy pk_grids vs hmfast:", mx(pk_np, pk_hm))
    print("numpy vs jax manual:", mx(pk_np, pk_jax))


if __name__ == "__main__":
    main()
