#!/usr/bin/env python3
"""Benchmark tszcuda vs classy_szlite: correctness + steady-state timing."""
from __future__ import annotations

import argparse
import ctypes
import json
import os
import statistics
import sys
import time
from pathlib import Path

import numpy as np

ELL_N = 50
M_N = 64
Z_N = 32


class TszCudaParams(ctypes.Structure):
    _fields_ = [
        ("P0", ctypes.c_double),
        ("c500", ctypes.c_double),
        ("alpha", ctypes.c_double),
        ("beta", ctypes.c_double),
        ("gamma", ctypes.c_double),
        ("B", ctypes.c_double),
        ("H0", ctypes.c_double),
        ("hm_consistency", ctypes.c_int),
        ("classy_mode", ctypes.c_int),
        ("k_damp", ctypes.c_double),
    ]


class TszCudaGrids(ctypes.Structure):
    _fields_ = [
        ("n_x", ctypes.c_int),
        ("n_m", ctypes.c_int),
        ("n_z", ctypes.c_int),
        ("n_ell", ctypes.c_int),
        ("n_pk", ctypes.c_int),
        ("x", ctypes.c_void_p),
        ("m", ctypes.c_void_p),
        ("z", ctypes.c_void_p),
        ("ell", ctypes.c_void_p),
        ("logm_w", ctypes.c_void_p),
    ]


class TszCudaTables(ctypes.Structure):
    _fields_ = [
        ("dndlnm", ctypes.c_void_p),
        ("bias", ctypes.c_void_p),
        ("n_min", ctypes.c_void_p),
        ("b1_min", ctypes.c_void_p),
        ("kernel", ctypes.c_void_p),
        ("comov_vol", ctypes.c_void_p),
        ("r_delta", ctypes.c_void_p),
        ("r_500c", ctypes.c_void_p),
        ("m500c", ctypes.c_void_p),
        ("H", ctypes.c_void_p),
        ("d_a", ctypes.c_void_p),
        ("pk_k_h", ctypes.c_void_p),
        ("pk_lin", ctypes.c_void_p),
        ("ell_delta", ctypes.c_void_p),
        ("y_ell", ctypes.c_void_p),
        ("fft_n", ctypes.c_int),
        ("fft_n_half", ctypes.c_int),
        ("fft_k", ctypes.c_void_p),
        ("fft_xfac", ctypes.c_void_p),
        ("fft_yfac", ctypes.c_void_p),
        ("fft_u_re", ctypes.c_void_p),
        ("fft_u_im", ctypes.c_void_p),
    ]


class TszCudaHandle(ctypes.Structure):
    pass


class TszCudaTiming(ctypes.Structure):
    _fields_ = [
        ("cl_1h_median_ms", ctypes.c_double),
        ("cl_2h_median_ms", ctypes.c_double),
        ("cl_tot_median_ms", ctypes.c_double),
        ("n_runs", ctypes.c_int),
    ]


def load_lib(path: Path) -> ctypes.CDLL:
    lib = ctypes.CDLL(str(path))
    lib.tszcuda_create.argtypes = [
        ctypes.POINTER(TszCudaParams),
        ctypes.POINTER(TszCudaGrids),
        ctypes.POINTER(TszCudaTables),
        ctypes.POINTER(ctypes.POINTER(TszCudaHandle)),
        ctypes.c_char_p,
        ctypes.c_size_t,
    ]
    lib.tszcuda_create.restype = ctypes.c_int
    lib.tszcuda_destroy.argtypes = [ctypes.POINTER(TszCudaHandle)]
    lib.tszcuda_run.argtypes = [
        ctypes.POINTER(TszCudaHandle),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_char_p,
        ctypes.c_size_t,
    ]
    lib.tszcuda_run.restype = ctypes.c_int
    lib.tszcuda_compute.argtypes = [
        ctypes.POINTER(TszCudaParams),
        ctypes.POINTER(TszCudaGrids),
        ctypes.POINTER(TszCudaTables),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(TszCudaTiming),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_size_t,
    ]
    lib.tszcuda_compute.restype = ctypes.c_int
    return lib


def make_args(data: np.lib.npyio.NpzFile):
    skip = {"fft_n", "fft_n_half", "hm_consistency", "classy_mode"}
    arrays = {
        k: np.ascontiguousarray(data[k], dtype=np.float64)
        for k in data.files
        if k not in skip and data[k].dtype != object
    }
    classy = int(data["classy_mode"]) if "classy_mode" in data.files else 0
    params = TszCudaParams(
        P0=float(data["P0"]),
        c500=float(data["c500"]),
        alpha=float(data["alpha"]),
        beta=float(data["beta"]),
        gamma=float(data["gamma"]),
        B=float(data["B"]),
        H0=float(data["H0"]),
        hm_consistency=int(data["hm_consistency"]) if "hm_consistency" in data.files else 0,
        classy_mode=classy,
        k_damp=0.0,
    )
    grids = TszCudaGrids(
        n_x=len(arrays["x"]),
        n_m=len(arrays["m"]),
        n_z=len(arrays["z"]),
        n_ell=len(arrays["ell"]),
        n_pk=len(arrays["pk_k_h"]),
        x=arrays["x"].ctypes.data_as(ctypes.c_void_p),
        m=arrays["m"].ctypes.data_as(ctypes.c_void_p),
        z=arrays["z"].ctypes.data_as(ctypes.c_void_p),
        ell=arrays["ell"].ctypes.data_as(ctypes.c_void_p),
        logm_w=arrays["logm_w"].ctypes.data_as(ctypes.c_void_p),
    )
    y_ptr = ctypes.c_void_p(0)
    if "y_ell" in arrays:
        y_ptr = arrays["y_ell"].ctypes.data_as(ctypes.c_void_p)
    tables = TszCudaTables(
        dndlnm=arrays["dndlnm"].ctypes.data_as(ctypes.c_void_p),
        bias=arrays["bias"].ctypes.data_as(ctypes.c_void_p),
        n_min=arrays["n_min"].ctypes.data_as(ctypes.c_void_p),
        b1_min=arrays["b1_min"].ctypes.data_as(ctypes.c_void_p),
        kernel=arrays["kernel"].ctypes.data_as(ctypes.c_void_p),
        comov_vol=arrays["comov_vol"].ctypes.data_as(ctypes.c_void_p),
        r_delta=arrays["r_delta"].ctypes.data_as(ctypes.c_void_p),
        r_500c=arrays["r_500c"].ctypes.data_as(ctypes.c_void_p),
        m500c=arrays["m500c"].ctypes.data_as(ctypes.c_void_p),
        H=arrays["H"].ctypes.data_as(ctypes.c_void_p),
        d_a=arrays["d_a"].ctypes.data_as(ctypes.c_void_p),
        pk_k_h=arrays["pk_k_h"].ctypes.data_as(ctypes.c_void_p),
        pk_lin=arrays["pk_lin"].ctypes.data_as(ctypes.c_void_p),
        ell_delta=arrays["ell_delta"].ctypes.data_as(ctypes.c_void_p),
        y_ell=y_ptr,
        fft_n=int(data["fft_n"]),
        fft_n_half=int(data["fft_n_half"]),
        fft_k=arrays["fft_k"].ctypes.data_as(ctypes.c_void_p),
        fft_xfac=arrays["fft_xfac"].ctypes.data_as(ctypes.c_void_p),
        fft_yfac=arrays["fft_yfac"].ctypes.data_as(ctypes.c_void_p),
        fft_u_re=arrays["fft_u_re"].ctypes.data_as(ctypes.c_void_p),
        fft_u_im=arrays["fft_u_im"].ctypes.data_as(ctypes.c_void_p),
    )
    return params, grids, tables, arrays


def bench_classy_szlite(n_warmup: int, n_runs: int, ell, m, z, profile, cosmo) -> dict:
    os.environ.setdefault("JAX_PLATFORMS", "cuda")
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    import jax
    import jax.numpy as jnp
    import classy_szlite as csl

    ell_j = jnp.asarray(ell)

    ev = csl.cl_yy_factory(cosmo, ell_j)
    t0 = time.perf_counter()
    cl1h, cl2h = ev(profile)
    cl1h.block_until_ready()
    cl2h.block_until_ready()
    compile_ms = (time.perf_counter() - t0) * 1000.0

    for _ in range(n_warmup):
        c1, c2 = ev(profile)
        c1.block_until_ready()
        c2.block_until_ready()

    times = []
    for _ in range(n_runs):
        t1 = time.perf_counter()
        c1, c2 = ev(profile)
        c1.block_until_ready()
        c2.block_until_ready()
        times.append((time.perf_counter() - t1) * 1000.0)

    return {
        "compile_ms": compile_ms,
        "median_ms": statistics.median(times),
        "all_ms": times,
        "device": str(jax.devices()[0]),
        "cl1h": np.asarray(cl1h),
        "cl2h": np.asarray(cl2h),
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--lib", default="build/libtszcuda.so")
    p.add_argument("--out", default="bench/results/benchmark.json")
    p.add_argument("--warmup", type=int, default=2)
    p.add_argument("--runs", type=int, default=8)
    p.add_argument("--skip-classy", action="store_true")
    args = p.parse_args()

    data = np.load(args.data)
    lib = load_lib(Path(args.lib))
    params, grids, tables, arrays = make_args(data)
    err = ctypes.create_string_buffer(512)

    handle = ctypes.POINTER(TszCudaHandle)()
    t_create = time.perf_counter()
    rc = lib.tszcuda_create(
        ctypes.byref(params), ctypes.byref(grids), ctypes.byref(tables),
        ctypes.byref(handle), err, len(err),
    )
    compile_ms = (time.perf_counter() - t_create) * 1000.0
    if rc != 0:
        sys.exit(f"tszcuda_create failed: {err.value.decode()}")

    cl1h = np.zeros(grids.n_ell, dtype=np.float64)
    cl2h = np.zeros(grids.n_ell, dtype=np.float64)
    for _ in range(args.warmup):
        if lib.tszcuda_run(
            handle,
            cl1h.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            cl2h.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            err, len(err),
        ) != 0:
            lib.tszcuda_destroy(handle)
            sys.exit(f"tszcuda_run failed: {err.value.decode()}")

    times = []
    for _ in range(args.runs):
        t0 = time.perf_counter()
        if lib.tszcuda_run(
            handle,
            cl1h.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            cl2h.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            err, len(err),
        ) != 0:
            lib.tszcuda_destroy(handle)
            sys.exit(f"tszcuda_run failed: {err.value.decode()}")
        times.append((time.perf_counter() - t0) * 1000.0)

    lib.tszcuda_destroy(handle)

    cl1h_ref = arrays["cl1h_ref"]
    cl2h_ref = arrays["cl2h_ref"]
    cl_tot = cl1h + cl2h
    cl_tot_ref = cl1h_ref + cl2h_ref

    def rel_err(a, b):
        denom = np.maximum(np.abs(b), 1e-30)
        return float(np.max(np.abs(a - b) / denom))

    result = {
        "tszcuda": {
            "compile_ms": compile_ms,
            "median_ms": statistics.median(times),
            "all_ms": times,
            "n_runs": args.runs,
        },
        "correctness_vs_classy_export": {
            "cl1h_max_rel_err": rel_err(cl1h, cl1h_ref),
            "cl2h_max_rel_err": rel_err(cl2h, cl2h_ref),
            "cl_tot_max_rel_err": rel_err(cl_tot, cl_tot_ref),
        },
    }

    if not args.skip_classy:
        import classy_szlite as csl
        cosmo = csl.CosmoParams(
            omega_b=0.02242, omega_cdm=0.11933, H0=67.66,
            tau_reio=0.0544, ln10_10_As=3.047, n_s=0.9665,
        )
        profile = csl.ProfileParamsA10(
            P0=float(data["P0"]), c500=float(data["c500"]),
            gamma=float(data["gamma"]), alpha=float(data["alpha"]),
            beta=float(data["beta"]), B=float(data["B"]),
        )
        csl_b = bench_classy_szlite(
            args.warmup, args.runs, arrays["ell"], arrays["m"], arrays["z"], profile, cosmo,
        )
        result["classy_szlite_jax_gpu"] = {
            "compile_ms": csl_b["compile_ms"],
            "median_ms": csl_b["median_ms"],
            "device": csl_b["device"],
            "all_ms": csl_b["all_ms"],
        }
        result["speedup_cuda_over_classy"] = (
            csl_b["median_ms"] / result["tszcuda"]["median_ms"]
        )

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
