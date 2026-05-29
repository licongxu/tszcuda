#!/usr/bin/env python3
"""Plot tSZ power spectrum: tszcuda vs classy_szlite reference."""
from __future__ import annotations

import argparse
import ctypes
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from benchmark import (
    TszCudaGrids,
    TszCudaHandle,
    TszCudaParams,
    TszCudaTables,
    load_lib,
    make_args,
)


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


def dl(cl: np.ndarray, ell: np.ndarray) -> np.ndarray:
    return cl * ell * (ell + 1) / (2 * np.pi)


def rel_stats(a: np.ndarray, b: np.ndarray) -> dict:
    denom = np.maximum(np.abs(b), 1e-30)
    rel = np.abs(a - b) / denom
    return {"max_rel_err": float(rel.max()), "mean_rel_err": float(rel.mean())}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True, help="ref.npz from export_classy_ref.py")
    p.add_argument("--lib", default="build/libtszcuda.so")
    p.add_argument("--out", default="bench/results/tsz_ps_compare.png")
    args = p.parse_args()

    data = np.load(args.data)
    lib = load_lib(Path(args.lib))
    params, grids, tables, arrays = make_args(data)

    ell = arrays["ell"]
    cl1h_cuda, cl2h_cuda = run_tszcuda(lib, params, grids, tables, len(ell))
    cl1h_ref = arrays["cl1h_ref"]
    cl2h_ref = arrays["cl2h_ref"]
    cl_tot_cuda = cl1h_cuda + cl2h_cuda
    cl_tot_ref = cl1h_ref + cl2h_ref

    stats = {
        "cl1h": rel_stats(cl1h_cuda, cl1h_ref),
        "cl2h": rel_stats(cl2h_cuda, cl2h_ref),
        "cl_tot": rel_stats(cl_tot_cuda, cl_tot_ref),
    }
    print("Correctness vs classy_szlite export:")
    for k, v in stats.items():
        print(f"  {k}: max_rel={v['max_rel_err']:.3e} mean_rel={v['mean_rel_err']:.3e}")

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    ax = axes[0]
    ax.loglog(ell, dl(cl1h_ref, ell), "--", color="C0", alpha=0.8, label="classy_szlite 1-halo")
    ax.loglog(ell, dl(cl2h_ref, ell), "--", color="C1", alpha=0.8, label="classy_szlite 2-halo")
    ax.loglog(ell, dl(cl_tot_ref, ell), "-", color="C2", lw=2, label="classy_szlite total")
    ax.loglog(ell, dl(cl1h_cuda, ell), ":", color="C0", lw=2, label="tszcuda 1-halo")
    ax.loglog(ell, dl(cl2h_cuda, ell), ":", color="C1", lw=2, label="tszcuda 2-halo")
    ax.loglog(ell, dl(cl_tot_cuda, ell), "-.", color="C2", lw=2, label="tszcuda total")
    ax.set_xlabel(r"Multipole $\ell$")
    ax.set_ylabel(r"$\ell(\ell+1)C_\ell^{yy} / 2\pi$")
    ax.set_title("tSZ power spectrum")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    ax = axes[1]
    ratio = cl_tot_cuda / np.maximum(cl_tot_ref, 1e-30)
    ax.semilogx(ell, ratio, "k-", lw=1.5)
    ax.axhline(1.0, color="gray", ls="--")
    ax.set_xlabel(r"Multipole $\ell$")
    ax.set_ylabel(r"$C_\ell^\mathrm{tszcuda} / C_\ell^\mathrm{classy\_szlite}$")
    ax.set_title("Total spectrum ratio")
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200, bbox_inches="tight")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
