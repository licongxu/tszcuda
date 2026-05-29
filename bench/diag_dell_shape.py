#!/usr/bin/env python3
"""Diagnose tSZ D_ell shape: export grid vs classy_szlite defaults."""
from __future__ import annotations

import argparse
from pathlib import Path

import jax.numpy as jnp
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import classy_szlite as csl
from classy_szlite.api import _a10_compute_g, _a10_setup_sbt
from classy_szlite.cosmology import build as build_cosmo_grids
from classy_szlite.hmf import build_halo_grids
from classy_szlite.power_spectrum import _y_ell_grid, cl_yy_1h_2h


def dl(cl, ell):
    return cl * ell * (ell + 1) / (2 * np.pi)


def run_export_style(cosmo_dict, profile, ell_j):
    """Current export_classy_ref.py conventions (coarse + no x_outSZ tables)."""
    m = np.logspace(10.0, 15.0, 64, dtype=np.float64)
    z = np.linspace(0.01, 3.0, 32, dtype=np.float64)
    z_j = jnp.asarray(z)
    cg = build_cosmo_grids(cosmo_dict, z_grid=z_j)
    hg = build_halo_grids(
        cg, cosmo_dict, delta_crit=500.0,
        m_min=float(m[0]), m_max=float(m[-1]), n_m=len(m),
    )
    pp = profile._asdict()
    cl1h, cl2h = cl_yy_1h_2h(
        ell_j, cg, hg, cosmo_dict, profile="arnaud10", profile_params=pp,
    )
    return np.asarray(cl1h + cl2h), "export (32z lin, 64m, m_max=1e15, full FT)"


def run_classy_default(cosmo, profile, ell_j):
    cl1h, cl2h = csl.cl_yy(cosmo, profile, ell_j)
    return np.asarray(cl1h + cl2h), "cl_yy default (100z geom, 200m, x_outSZ=4)"


def run_export_grid_truncated(cosmo_dict, profile, ell_j):
    """Export z/m grid but with cl_yy-style truncated A10 FT tables."""
    m = np.logspace(10.0, 15.0, 64, dtype=np.float64)
    z = np.linspace(0.01, 3.0, 32, dtype=np.float64)
    z_j = jnp.asarray(z)
    cg = build_cosmo_grids(cosmo_dict, z_grid=z_j)
    hg = build_halo_grids(
        cg, cosmo_dict, delta_crit=500.0,
        m_min=float(m[0]), m_max=float(m[-1]), n_m=len(m),
    )
    pp = profile._asdict()
    u_jax, sb, log_s = _a10_setup_sbt(4.0, pp.get("c500", 1.156))
    g_tab = _a10_compute_g(sb, u_jax, pp["gamma"], pp["alpha"], pp["beta"])
    pp = dict(pp, _g_table=g_tab, _log_s_grid=log_s)
    cl1h, cl2h = cl_yy_1h_2h(
        ell_j, cg, hg, cosmo_dict, profile="arnaud10", profile_params=pp,
    )
    return np.asarray(cl1h + cl2h), "export grid + x_outSZ=4 FT"


def run_classy_geom_z(cosmo_dict, profile, ell_j):
    """Classy defaults but same m range as export."""
    m = np.geomspace(1e10, 3.5e15, 200, dtype=np.float64)
    z = np.geomspace(0.005, 3.0, 100, dtype=np.float64)
    z_j = jnp.asarray(z)
    cg = build_cosmo_grids(cosmo_dict, z_grid=z_j)
    hg = build_halo_grids(
        cg, cosmo_dict, delta_crit=500.0,
        m_min=float(m[0]), m_max=float(m[-1]), n_m=len(m),
    )
    pp = profile._asdict()
    u_jax, sb, log_s = _a10_setup_sbt(4.0, pp.get("c500", 1.156))
    g_tab = _a10_compute_g(sb, u_jax, pp["gamma"], pp["alpha"], pp["beta"])
    pp = dict(pp, _g_table=g_tab, _log_s_grid=log_s)
    cl1h, cl2h = cl_yy_1h_2h(
        ell_j, cg, hg, cosmo_dict, profile="arnaud10", profile_params=pp,
    )
    return np.asarray(cl1h + cl2h), "classy grids (100z geom, 200m, m_max=3.5e15)"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="bench/results/dell_shape_diag.png")
    args = p.parse_args()

    cosmo = csl.CosmoParams(
        omega_b=0.02242, omega_cdm=0.11933, H0=67.66,
        tau_reio=0.0544, ln10_10_As=3.047, n_s=0.9665,
    )
    profile = csl.ProfileParamsA10(B=1.4)
    cosmo_dict = csl.cosmo_to_dict(cosmo)
    ell = np.geomspace(10.0, 10000.0, 80, dtype=np.float64)
    ell_j = jnp.asarray(ell)

    curves = [
        run_export_style(cosmo_dict, profile, ell_j),
        run_export_grid_truncated(cosmo_dict, profile, ell_j),
        run_classy_geom_z(cosmo_dict, profile, ell_j),
        run_classy_default(cosmo, profile, ell_j),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    ax = axes[0]
    for cl_tot, label in curves:
        ax.loglog(ell, dl(cl_tot, ell), lw=2, label=label)
    ax.set_xlabel(r"$\ell$")
    ax.set_ylabel(r"$D_\ell$")
    ax.set_title("tSZ total — what drives the shape?")
    ax.legend(fontsize=7)
    ax.grid(True, alpha=0.3)

    ax = axes[1]
    ref = curves[-1][0]
    for cl_tot, label in curves[:-1]:
        ax.semilogx(ell, cl_tot / np.maximum(ref, 1e-30), lw=2, label=f"{label} / default")
    ax.axhline(1.0, color="gray", ls="--")
    ax.set_xlabel(r"$\ell$")
    ax.set_ylabel("ratio to cl_yy default")
    ax.set_title("Low-ℓ shoulder source")
    ax.legend(fontsize=7)
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200, bbox_inches="tight")
    print(f"Wrote {out}")
    for cl_tot, label in curves:
        i = np.argmax(dl(cl_tot, ell))
        print(f"{label}: peak ell={ell[i]:.0f}, 1e12*D_peak={dl(cl_tot, ell)[i]*1e12:.4f}")


if __name__ == "__main__":
    main()
