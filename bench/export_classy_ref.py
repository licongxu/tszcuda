#!/usr/bin/env python3
"""Export tszcuda benchmark grids/tables from classy_szlite."""
from __future__ import annotations

import argparse
import math

import jax.numpy as jnp
import numpy as np

import classy_szlite as csl
from classy_szlite.api import _a10_compute_g, _a10_setup_sbt
from classy_szlite.cosmology import build as build_cosmo_grids
from classy_szlite.hmf import build_halo_grids
from classy_szlite.power_spectrum import _y_ell_grid, cl_yy_1h_2h

ELL = (10.0, 10000.0, 80)
M_MIN = 1e10
M_MAX = 3.5e15
N_M = 200
Z_MIN = 0.005
Z_MAX = 3.0
N_Z = 100
B_DEFAULT = 1.4
X_OUT_SZ = 4.0


def logm_weights(m: np.ndarray) -> np.ndarray:
    logm = np.log(m)
    dm = np.diff(logm)
    return np.concatenate([np.array([dm[0]]), dm[:-1] + dm[1], np.array([dm[-1]])]) * 0.5


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--B", type=float, default=B_DEFAULT)
    args = p.parse_args()

    cosmo = csl.CosmoParams(
        omega_b=0.02242,
        omega_cdm=0.11933,
        H0=67.66,
        tau_reio=0.0544,
        ln10_10_As=3.047,
        n_s=0.9665,
    )
    profile = csl.ProfileParamsA10(B=args.B)
    cosmo_dict = csl.cosmo_to_dict(cosmo)

    m = np.geomspace(M_MIN, M_MAX, N_M, dtype=np.float64)
    z = np.geomspace(Z_MIN, Z_MAX, N_Z, dtype=np.float64)
    ell = np.geomspace(ELL[0], ELL[1], ELL[2], dtype=np.float64)

    z_j = jnp.asarray(z)
    ell_j = jnp.asarray(ell)

    cg = build_cosmo_grids(cosmo_dict, z_grid=z_j)
    hg = build_halo_grids(
        cg, cosmo_dict, delta_crit=500.0,
        m_min=float(m[0]), m_max=float(m[-1]), n_m=len(m),
    )

    c_km_s = 299792.458
    dndlnm = np.asarray(hg.dndlnm, dtype=np.float64).T  # (nm, nz)
    bias = np.asarray(hg.bias, dtype=np.float64).T

    d_a = np.asarray(cg.Da, dtype=np.float64)
    chi = np.asarray(cg.chi, dtype=np.float64)
    H_km = np.asarray(cg.Hz, dtype=np.float64) * c_km_s
    comov_vol = (chi ** 2) / np.asarray(cg.Hz, dtype=np.float64)

    rho_crit_z = np.asarray(hg.rho_crit_z, dtype=np.float64)
    M_eff = m[:, None] / args.B
    r_delta_prof = np.power(
        3.0 * M_eff / (4.0 * np.pi * 500.0 * rho_crit_z[None, :]),
        1.0 / 3.0,
    )
    r_delta_native = r_delta_prof * (args.B ** (1.0 / 3.0))
    ell_delta = d_a[None, :] / r_delta_prof
    m500c = np.broadcast_to((m / args.B)[:, None], (len(m), len(z)))
    r_500c = r_delta_prof

    pk_k = np.asarray(cg.k, dtype=np.float64)
    pk_lin = np.asarray(cg.pk, dtype=np.float64)

    pp = profile._asdict()
    u_jax, sb, log_s = _a10_setup_sbt(X_OUT_SZ, pp.get("c500", 1.156))
    g_tab = _a10_compute_g(sb, u_jax, pp["gamma"], pp["alpha"], pp["beta"])
    pp = dict(pp, _g_table=g_tab, _log_s_grid=log_s)

    y_ell, _ = _y_ell_grid(ell_j, cg, hg, cosmo_dict, "arnaud10", pp)
    y_ell_np = np.asarray(y_ell, dtype=np.float64)  # (nell, nz, nm)
    y_ell_export = np.transpose(y_ell_np, (0, 2, 1)).reshape(-1)

    cl1h_ref, cl2h_ref = cl_yy_1h_2h(
        ell_j, cg, hg, cosmo_dict, profile="arnaud10", profile_params=pp,
    )
    cl1h_ref = np.asarray(cl1h_ref, dtype=np.float64)
    cl2h_ref = np.asarray(cl2h_ref, dtype=np.float64)

    # Legacy GNFW/Hankel fields (unused in classy_mode; placeholders for API compat)
    x = np.logspace(-6, 6, 1024, dtype=np.float64)
    import mcfit.transforms as mct
    hankel = mct.Hankel(x, nu=0.5, lowring=True)
    fft_n = int(hankel.N)
    fft_n_half = fft_n // 2 + 1
    kernel = np.zeros(len(z), dtype=np.float64)

    np.savez(
        args.out,
        x=x,
        m=m,
        z=z,
        ell=ell,
        logm_w=logm_weights(m),
        dndlnm=dndlnm,
        bias=bias,
        n_min=np.zeros(len(z)),
        b1_min=np.zeros(len(z)),
        kernel=kernel,
        comov_vol=comov_vol,
        d_a=d_a,
        H=H_km,
        H0=float(cosmo.H0),
        r_delta=r_delta_native,
        m500c=m500c,
        r_500c=r_500c,
        ell_delta=ell_delta,
        pk_k_h=pk_k,
        pk_lin=pk_lin,
        y_ell=y_ell_export,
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
        B=args.B,
        hm_consistency=0,
        classy_mode=1,
    )
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
