#!/usr/bin/env python3
"""Benchmark tszcuda tSZ C_l against classy_szlite reference."""
from __future__ import annotations

import argparse
import ctypes
import json
import sys
from pathlib import Path

import jax.numpy as jnp
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import classy_szlite as csl

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from benchmark import (  # noqa: E402
    TszCudaHandle,
    load_lib,
    make_args,
)


def dl(cl: np.ndarray, ell: np.ndarray) -> np.ndarray:
    return cl * ell * (ell + 1) / (2 * np.pi)


def rel_stats(a: np.ndarray, b: np.ndarray) -> dict:
    mask = np.isfinite(a) & np.isfinite(b) & (np.abs(b) > 0)
    if not mask.any():
        return {"max_rel_err": float("nan"), "mean_rel_err": float("nan"), "mean_ratio": float("nan")}
    rel = np.abs(a[mask] - b[mask]) / np.abs(b[mask])
    return {
        "max_rel_err": float(rel.max()),
        "mean_rel_err": float(rel.mean()),
        "mean_ratio": float(np.mean(a[mask]) / np.mean(b[mask])),
    }


def run_tszcuda(lib, params, grids, tables, nell: int):
    err = ctypes.create_string_buffer(512)
    handle = ctypes.POINTER(TszCudaHandle)()
    if lib.tszcuda_create(
        ctypes.byref(params), ctypes.byref(grids), ctypes.byref(tables),
        ctypes.byref(handle), err, len(err),
    ) != 0:
        raise RuntimeError(f"tszcuda_create: {err.value.decode()}")
    cl1h = np.zeros(nell, dtype=np.float64)
    cl2h = np.zeros(nell, dtype=np.float64)
    if lib.tszcuda_run(
        handle,
        cl1h.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        cl2h.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        err, len(err),
    ) != 0:
        lib.tszcuda_destroy(handle)
        raise RuntimeError(f"tszcuda_run: {err.value.decode()}")
    lib.tszcuda_destroy(handle)
    return cl1h, cl2h


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True, help="ref.npz (tszcuda input tables)")
    p.add_argument("--lib", default="build/libtszcuda.so")
    p.add_argument("--out-dir", default="bench/results")
    p.add_argument("--live", action="store_true",
                   help="Also run live classy_szlite (same z/m grid as export)")
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    data = np.load(args.data)
    B = float(data["B"])
    ell_np = np.asarray(data["ell"], dtype=np.float64)

    lib = load_lib(Path(args.lib))
    params, grids, tables, _ = make_args(data)
    cl1h_cuda, cl2h_cuda = run_tszcuda(lib, params, grids, tables, len(ell_np))
    cl_tot_cuda = cl1h_cuda + cl2h_cuda

    cl1h_ref = np.asarray(data["cl1h_ref"], dtype=np.float64)
    cl2h_ref = np.asarray(data["cl2h_ref"], dtype=np.float64)
    cl_tot_ref = cl1h_ref + cl2h_ref

    stats = {
        "B": B,
        "tszcuda_vs_classy_export": {
            "cl1h": rel_stats(cl1h_cuda, cl1h_ref),
            "cl2h": rel_stats(cl2h_cuda, cl2h_ref),
            "cl_tot": rel_stats(cl_tot_cuda, cl_tot_ref),
        },
    }

    cl1h_csl, cl2h_csl = cl1h_ref, cl2h_ref
    cl_tot_csl = cl_tot_ref
    if args.live:
        cosmo = csl.CosmoParams(
            omega_b=0.02242,
            omega_cdm=0.11933,
            H0=67.66,
            tau_reio=0.0544,
            ln10_10_As=3.047,
            n_s=0.9665,
        )
        profile = csl.ProfileParamsA10(
            P0=float(data["P0"]),
            c500=float(data["c500"]),
            gamma=float(data["gamma"]),
            alpha=float(data["alpha"]),
            beta=float(data["beta"]),
            B=B,
        )
        n_z = len(data["z"])
        n_m = len(data["m"])
        cl1h_csl, cl2h_csl = csl.cl_yy(
            cosmo, profile, jnp.asarray(ell_np), n_z=n_z, n_m=n_m,
        )
        cl1h_csl = np.asarray(cl1h_csl)
        cl2h_csl = np.asarray(cl2h_csl)
        cl_tot_csl = cl1h_csl + cl2h_csl
        stats["tszcuda_vs_classy_live"] = {
            "cl1h": rel_stats(cl1h_cuda, cl1h_csl),
            "cl2h": rel_stats(cl2h_cuda, cl2h_csl),
            "cl_tot": rel_stats(cl_tot_cuda, cl_tot_csl),
            "n_z": n_z,
            "n_m": n_m,
        }

    D1_cuda, D2_cuda, Dt_cuda = dl(cl1h_cuda, ell_np), dl(cl2h_cuda, ell_np), dl(cl_tot_cuda, ell_np)
    D1_csl, D2_csl, Dt_csl = dl(cl1h_csl, ell_np), dl(cl2h_csl, ell_np), dl(cl_tot_csl, ell_np)
    stats["D_ell_peak"] = {
        "classy_szlite": {
            "ell": float(ell_np[np.argmax(Dt_csl)]),
            "D_tot": float(Dt_csl.max()),
            "D_tot_x1e12": float(Dt_csl.max() * 1e12),
        },
        "tszcuda": {
            "ell": float(ell_np[np.argmax(Dt_cuda)]),
            "D_tot": float(Dt_cuda.max()),
            "D_tot_x1e12": float(Dt_cuda.max() * 1e12),
        },
    }
    stats["tszcuda_finite"] = bool(np.isfinite(cl_tot_cuda).all())

    print("=== tszcuda vs classy_szlite (export reference) ===")
    print(json.dumps(stats, indent=2))

    ratio_tot = cl_tot_cuda / np.maximum(cl_tot_csl, 1e-30)
    print("\nell, D_tot(cuda), D_tot(csl), ratio")
    step = max(1, len(ell_np) // 12)
    for i in range(0, len(ell_np), step):
        print(f"{ell_np[i]:8.1f} {Dt_cuda[i]:12.4e} {Dt_csl[i]:12.4e} {ratio_tot[i]:8.4f}")

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    ax = axes[0, 0]
    ax.loglog(ell_np, Dt_csl, "k-", lw=2, label="classy_szlite total")
    ax.loglog(ell_np, D1_csl, "C0--", alpha=0.8, label="classy_szlite 1h")
    ax.loglog(ell_np, D2_csl, "C1--", alpha=0.8, label="classy_szlite 2h")
    ax.loglog(ell_np, Dt_cuda, "r:", lw=2, label="tszcuda total")
    ax.loglog(ell_np, D1_cuda, color="C0", ls=":", label="tszcuda 1h")
    ax.loglog(ell_np, D2_cuda, color="C1", ls=":", label="tszcuda 2h")
    ax.set_xlabel(r"$\ell$")
    ax.set_ylabel(r"$D_\ell = \ell(\ell+1)C_\ell/(2\pi)$")
    ax.set_title(f"tSZ D_ell (B={B})")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    ax = axes[0, 1]
    ax.semilogx(ell_np, ratio_tot, "k-", label="total")
    ax.semilogx(ell_np, cl1h_cuda / np.maximum(cl1h_csl, 1e-30), "C0--", label="1-halo")
    ax.axhline(1.0, color="gray", ls="--")
    ax.set_xlabel(r"$\ell$")
    ax.set_ylabel("tszcuda / classy_szlite")
    ax.legend()
    ax.grid(True, alpha=0.3)

    ax = axes[1, 0]
    ax.loglog(ell_np, Dt_csl * 1e12, "k-", lw=2, label="classy_szlite")
    ax.loglog(ell_np, Dt_cuda * 1e12, "r:", lw=2, label="tszcuda")
    ax.set_xlabel(r"$\ell$")
    ax.set_ylabel(r"$10^{12} \times D_\ell$")
    ax.set_title("Likelihood-scale D_ell (~μK²)")
    ax.legend()
    ax.grid(True, alpha=0.3)

    ax = axes[1, 1]
    ax.semilogx(ell_np, (Dt_cuda - Dt_csl) / np.maximum(Dt_csl, 1e-30), "k-")
    ax.axhline(0, color="gray", ls="--")
    ax.set_xlabel(r"$\ell$")
    ax.set_ylabel(r"relative diff (total)")
    ax.set_title(r"$(D_\ell^\mathrm{cuda}-D_\ell^\mathrm{csl})/D_\ell^\mathrm{csl}$")
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    png = out_dir / "tszcuda_vs_classy_szlite.png"
    fig.savefig(png, dpi=200, bbox_inches="tight")

    json_path = out_dir / "tszcuda_vs_classy_szlite.json"
    json_path.write_text(json.dumps(stats, indent=2) + "\n")
    print(f"\nWrote {png}")
    print(f"Wrote {json_path}")


if __name__ == "__main__":
    main()
