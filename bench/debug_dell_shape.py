#!/usr/bin/env python3
"""Diagnose tSZ D_ell shape: components, resolution, kernel, vs literature scale."""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import jax
import jax.numpy as jnp
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

jax.config.update("jax_enable_x64", True)

from hmfast.cosmology import Cosmology
from hmfast.halos import HaloModel
from hmfast.halos.profiles import GNFWPressureProfile
from hmfast.tracers import tSZTracer
from hmfast.utils import Const


def dl(cl: np.ndarray, ell: np.ndarray) -> np.ndarray:
    return cl * ell * (ell + 1) / (2 * np.pi)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", default="bench/results")
    args = p.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cosmo = Cosmology(emulator_set="lcdm:v1")
    hm = HaloModel(cosmology=cosmo)
    tsz = tSZTracer(profile=GNFWPressureProfile())

    # Benchmark grids (same as export_hmfast_ref.py)
    ell_coarse = jnp.geomspace(10.0, 10000.0, 50)
    m64 = jnp.geomspace(1e10, 1e15, 64)
    z32 = jnp.linspace(0.01, 3.0, 32)

    # Finer ell for shape diagnosis
    ell_fine = jnp.geomspace(10.0, 10000.0, 400)

    block = getattr(jax, "block_until_ready", lambda x: x)

    print("=== tSZ D_ell shape diagnostic ===")
    print(f"JAX device: {jax.devices()[0]}")

    # --- 1. Components on benchmark grid ---
    cl1h = np.asarray(block(hm.cl_1h(tsz, tsz, l=ell_coarse, m=m64, z=z32, k_damp=0.0)))
    cl2h = np.asarray(block(hm.cl_2h(tsz, tsz, l=ell_coarse, m=m64, z=z32)))
    ell = np.asarray(ell_coarse)
    D1, D2, Dt = dl(cl1h, ell), dl(cl2h, ell), dl(cl1h + cl2h, ell)

    print("\n--- Coarse grid (50 ell, Nm=64, Nz=32) ---")
    print(f"{'ell':>8} {'D1h':>12} {'D2h':>12} {'Dtot':>12} {'D2h/D1h':>10}")
    for i in range(len(ell)):
        if i < 8 or i % 5 == 0 or i >= len(ell) - 3:
            r = D2[i] / max(D1[i], 1e-30)
            print(f"{ell[i]:8.1f} {D1[i]:12.4e} {D2[i]:12.4e} {Dt[i]:12.4e} {r:10.3f}")

    # Find local maxima in D1h (non-monotonic = "shoulder")
    dD = np.diff(np.log(D1))
    bumps = np.where(dD[:-1] > 0)[0] + 1  # rising then falling
    print(f"\n1-halo D_ell local maxima (shoulders) at ell indices: {bumps.tolist()}")
    for idx in bumps[:5]:
        print(f"  shoulder at ell={ell[idx]:.0f}, D1h={D1[idx]:.3e}")

    # --- 2. Finer ell resolution (same m,z) ---
    cl1h_f = np.asarray(block(hm.cl_1h(tsz, tsz, l=ell_fine, m=m64, z=z32, k_damp=0.0)))
    cl2h_f = np.asarray(block(hm.cl_2h(tsz, tsz, l=ell_fine, m=m64, z=z32)))
    ell_f = np.asarray(ell_fine)
    D1f = dl(cl1h_f, ell_f)

    # --- 3. Coarser mass/redshift (make_figures.py style) ---
    m20 = jnp.geomspace(1e11, 1e15, 20)
    z15 = jnp.linspace(0.01, 3.0, 15)
    ell30 = jnp.logspace(1, 4, 30)
    cl1h_small = np.asarray(block(hm.cl_1h(tsz, tsz, l=ell30, m=m20, z=z15, k_damp=0.0)))
    cl2h_small = np.asarray(block(hm.cl_2h(tsz, tsz, l=ell30, m=m20, z=z15)))
    ell_s = np.asarray(ell30)
    D1s = dl(cl1h_small, ell_s)
    D2s = dl(cl2h_small, ell_s)

    print("\n--- Small grid (30 ell, Nm=20, Nz=15) ---")
    dDs = np.diff(np.log(D1s))
    bumps_s = np.where(dDs[:-1] > 0)[0] + 1
    print(f"1-halo shoulders: {[f'ell={ell_s[i]:.0f}' for i in bumps_s[:5]]}")
    print(f"D1h peak ell={ell_s[np.argmax(D1s)]:.0f}, D1h(peak)={D1s.max():.3e}")

    # --- 4. Kernel / units check ---
    z_arr = np.asarray(z32)
    k_kernel = np.asarray(tsz.kernel(cosmo, z32))
    comov = np.asarray(cosmo.comoving_volume_element(z32))
    h = float(cosmo.H0) / 100.0
    m_e = Const._m_e_ * Const._c_**2 / Const._eV_
    sigma_T = Const._sigma_T_ * 1e6
    mpc_cm = Const._Mpc_over_m_ / h

    # Alternative kernel with Mpc/h → cm (unused in hmfast)
    k_alt = (sigma_T / m_e) * mpc_cm / (1 + z_arr)

    print("\n--- Kernel / volume at z=0.01 and z=1 ---")
    for zi in [0, 15]:
        print(f"  z={z_arr[zi]:.3f}: kernel={k_kernel[zi]:.6e}, kernel*mpc/h={k_alt[zi]:.6e}, "
              f"comov_vol={comov[zi]:.6e}, ratio={k_alt[zi]/k_kernel[zi]:.3e}")

    # Planck-like scale: multiply D_ell by 1e12 for microK^2 convention
    print("\n--- Scaled D_ell (×10^12, Cobaya data convention) ---")
    peak_idx = int(np.argmax(Dt))
    print(f"  D_tot peak at ell={ell[peak_idx]:.0f}: raw={Dt[peak_idx]:.3e}, "
          f"×1e12={Dt[peak_idx]*1e12:.3f}")

    # --- 5. u_ell interpolation sanity at low ell ---
    m_test = jnp.array([1e14, 1e15])
    z_test = jnp.array([0.5, 1.0])
    k_nat, ed, u_ell = tsz.profile._u_ell_native(hm, m_test, z_test)
    k_nat = np.asarray(k_nat)
    ed = np.asarray(ed)
    u_ell = np.asarray(u_ell)
    ell_q = np.array([10, 50, 100, 300, 1000, 3000])
    print("\n--- u_ell query vs native grid (m=1e14, z=0.5) ---")
    print(f"  k_native range: [{k_nat[0]:.4e}, {k_nat[-1]:.4e}], Nk={len(k_nat)}")
    q_vals = ell_q / ed[0, 0]  # m=1e14, z=0.5
    print(f"  q=ell/ell_delta for low ell: {q_vals}")
    oob_low = q_vals < k_nat[0]
    oob_high = q_vals > k_nat[-1]
    print(f"  out-of-bounds (below k_nat): {oob_low.sum()}/{len(q_vals)}")
    print(f"  out-of-bounds (above k_nat): {oob_high.sum()}/{len(q_vals)}")

    # --- Plot ---
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    ax = axes[0, 0]
    ax.loglog(ell, D1, "C0--", label="1-halo (coarse)")
    ax.loglog(ell, D2, "C1--", label="2-halo (coarse)")
    ax.loglog(ell, Dt, "k-", lw=2, label="total (coarse)")
    ax.loglog(ell_f, dl(cl1h_f, ell_f), "C0:", alpha=0.7, label="1-halo (400 ell)")
    ax.loglog(ell_s, D1s, "C2-.", label="1-halo (small grid)")
    ax.set_xlabel(r"$\ell$")
    ax.set_ylabel(r"$D_\ell = \ell(\ell+1)C_\ell/(2\pi)$")
    ax.set_title("tSZ components — resolution comparison")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    ax = axes[0, 1]
    ax.loglog(ell, D1 / np.maximum(D2, 1e-30), "k-")
    ax.set_xlabel(r"$\ell$")
    ax.set_ylabel(r"$D_\ell^{1h} / D_\ell^{2h}$")
    ax.set_title("1-halo / 2-halo ratio")
    ax.grid(True, alpha=0.3)

    ax = axes[1, 0]
    ax.semilogx(ell_f, np.gradient(np.log(D1f), np.log(ell_f)), "C0-", lw=0.8)
    ax.axhline(0, color="gray", ls="--")
    ax.set_xlabel(r"$\ell$")
    ax.set_ylabel(r"$d \ln D_\ell^{1h} / d \ln \ell$")
    ax.set_title("1-halo slope (shoulder = positive bump then drop)")
    ax.grid(True, alpha=0.3)

    ax = axes[1, 1]
    ax.loglog(ell, Dt * 1e12, "k-", label=r"$10^{12} D_\ell$ (Cobaya scale)")
    ax.set_xlabel(r"$\ell$")
    ax.set_ylabel(r"$10^{12} \times D_\ell$")
    ax.set_title("Physical scaling for likelihood data")
    ax.legend()
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    out_png = out_dir / "dell_shape_debug.png"
    fig.savefig(out_png, dpi=200, bbox_inches="tight")
    print(f"\nWrote {out_png}")


if __name__ == "__main__":
    main()
