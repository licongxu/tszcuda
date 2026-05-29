#!/usr/bin/env python3
"""Timing experiments: sequential MCMC-style vs batched parameter-grid evaluation."""
from __future__ import annotations

import argparse
import ctypes
import json
import os
import statistics
import sys
import time
from pathlib import Path
from typing import Callable

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from benchmark import TszCudaHandle, load_lib, make_args  # noqa: E402


def summarize(times: list[float]) -> dict:
    a = np.asarray(times, dtype=np.float64)
    return {
        "n": len(times),
        "median_ms": float(statistics.median(times)),
        "mean_ms": float(a.mean()),
        "std_ms": float(a.std()),
        "p95_ms": float(np.percentile(a, 95)),
        "min_ms": float(a.min()),
        "max_ms": float(a.max()),
    }


def bench_sequential(fn: Callable, n_warmup: int, n_runs: int) -> dict:
    for _ in range(n_warmup):
        fn()
    times = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        fn()
        times.append((time.perf_counter() - t0) * 1000.0)
    return summarize(times)


def bench_classy(cosmo, ell, n_warmup: int, n_runs: int, batch_size: int) -> dict:
    os.environ.setdefault("JAX_PLATFORMS", "cuda")
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    import jax
    import jax.numpy as jnp
    import classy_szlite as csl

    ell_j = jnp.asarray(ell)
    rng = np.random.default_rng(42)
    B = 1.4

    def sample_profile():
        return csl.ProfileParamsA10(
            P0=float(rng.uniform(4.0, 12.0)),
            beta=float(rng.uniform(3.0, 7.0)),
            B=B,
        )

    ref = csl.ProfileParamsA10(B=B)
    out: dict = {"device": str(jax.devices()[0]), "ell_bins": len(ell)}

    # --- one-time factory setup ---
    t0 = time.perf_counter()
    ev = csl.cl_yy_factory(cosmo, ell_j)
    _ = ev(ref)
    jax.block_until_ready(_)
    out["factory_setup_ms"] = (time.perf_counter() - t0) * 1000.0

    # 1) sequential, fixed profile (old benchmark)
    def fixed_call():
        c1, c2 = ev(ref)
        c1.block_until_ready()
        c2.block_until_ready()

    out["classy_seq_fixed_profile"] = bench_sequential(fixed_call, n_warmup, n_runs)
    out["classy_seq_fixed_profile"]["description"] = (
        "cl_yy_factory; same ProfileParamsA10 each call (optimistic sequential)"
    )

    # 2) sequential, varying profile (MCMC-like)
    def varying_call():
        p = sample_profile()
        c1, c2 = ev(p)
        c1.block_until_ready()
        c2.block_until_ready()

    out["classy_seq_varying_profile"] = bench_sequential(varying_call, n_warmup, n_runs)
    out["classy_seq_varying_profile"]["description"] = (
        "cl_yy_factory; fresh random P0,beta each call (MCMC-relevant sequential)"
    )

    # 3) sequential with gradient (NUTS inner loop)
    def loss(profile):
        c1, c2 = ev(profile)
        return jnp.sum(c1 + c2)

    grad_fn = jax.jit(jax.grad(loss))

    def grad_call():
        p = sample_profile()
        g = grad_fn(p)
        jax.block_until_ready(g)

    # warmup grad
    for _ in range(max(2, n_warmup)):
        grad_call()
    out["classy_seq_varying_grad"] = bench_sequential(grad_call, n_warmup, n_runs)
    out["classy_seq_varying_grad"]["description"] = (
        "jax.grad through cl_yy_factory; varying profile each call (NUTS-like)"
    )

    # 4) full cl_yy pipeline each call (rebuilds cosmology grids every time)
    def full_call():
        p = sample_profile()
        c1, c2 = csl.cl_yy(cosmo, p, ell_j)
        c1.block_until_ready()
        c2.block_until_ready()

    out["classy_seq_full_cl_yy"] = bench_sequential(full_call, max(1, n_warmup - 1), min(n_runs, 20))
    out["classy_seq_full_cl_yy"]["description"] = (
        "cl_yy full pipeline per call (not recommended for MCMC; upper reference)"
    )

    # 5) batched vmap over a parameter grid (NOT sequential MCMC)
    P0s = jnp.linspace(4.0, 12.0, batch_size)
    betas = jnp.linspace(3.0, 7.0, batch_size)
    profiles = jax.vmap(lambda p0, b: csl.ProfileParamsA10(P0=p0, beta=b, B=B))(P0s, betas)
    ev_batch = jax.jit(jax.vmap(ev))

    def batch_call():
        c1, c2 = ev_batch(profiles)
        c1.block_until_ready()
        c2.block_until_ready()

    for _ in range(n_warmup):
        batch_call()
    t0 = time.perf_counter()
    batch_call()
    batch_warm_ms = (time.perf_counter() - t0) * 1000.0
    batch_stats = bench_sequential(batch_call, n_warmup, n_runs)
    batch_stats["batch_size"] = batch_size
    batch_stats["total_median_ms"] = batch_stats["median_ms"]
    batch_stats["per_eval_amortized_ms"] = batch_stats["median_ms"] / batch_size
    batch_stats["description"] = (
        f"vmap×{batch_size} over pre-set profile grid; amortized ms/eval is NOT MCMC step latency"
    )
    batch_stats["first_batch_after_compile_ms"] = batch_warm_ms
    out[f"classy_vmap_x{batch_size}"] = batch_stats

    return out


def bench_tszcuda(lib, params, grids, tables, nell: int, n_warmup: int, n_runs: int) -> dict:
    err = ctypes.create_string_buffer(512)
    cl1h = np.zeros(nell, dtype=np.float64)
    cl2h = np.zeros(nell, dtype=np.float64)
    out: dict = {}

    # A) create once + sequential run (integration-only lower bound)
    handle = ctypes.POINTER(TszCudaHandle)()
    t0 = time.perf_counter()
    if lib.tszcuda_create(
        ctypes.byref(params), ctypes.byref(grids), ctypes.byref(tables),
        ctypes.byref(handle), err, len(err),
    ) != 0:
        raise RuntimeError(f"tszcuda_create: {err.value.decode()}")
    out["create_ms"] = (time.perf_counter() - t0) * 1000.0

    def run_once():
        if lib.tszcuda_run(
            handle,
            cl1h.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            cl2h.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            err, len(err),
        ) != 0:
            raise RuntimeError(f"tszcuda_run: {err.value.decode()}")

    out["tszcuda_seq_fixed_yell"] = bench_sequential(run_once, n_warmup, n_runs)
    out["tszcuda_seq_fixed_yell"]["description"] = (
        "CUDA Graph replay; y_ell fixed at create (integration-only MCMC lower bound)"
    )
    lib.tszcuda_destroy(handle)

    # B) naive sequential: create + run + destroy every call (bad but informative)
    def create_run_destroy():
        h = ctypes.POINTER(TszCudaHandle)()
        if lib.tszcuda_create(
            ctypes.byref(params), ctypes.byref(grids), ctypes.byref(tables),
            ctypes.byref(h), err, len(err),
        ) != 0:
            raise RuntimeError(f"tszcuda_create: {err.value.decode()}")
        if lib.tszcuda_run(
            h,
            cl1h.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            cl2h.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            err, len(err),
        ) != 0:
            lib.tszcuda_destroy(h)
            raise RuntimeError(f"tszcuda_run: {err.value.decode()}")
        lib.tszcuda_destroy(h)

    # one warmup
    create_run_destroy()
    out["tszcuda_seq_create_run_destroy"] = bench_sequential(
        create_run_destroy, max(1, n_warmup - 1), min(n_runs, 20),
    )
    out["tszcuda_seq_create_run_destroy"]["description"] = (
        "create+run+destroy each call at fixed y_ell (avoid in production)"
    )

    return out


def plot_results(results: dict, out_png: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = []
    medians = []
    colors = []

    seq_items = [
        ("tszcuda_seq_fixed_yell", "tszcuda\nseq fixed $y_\\ell$", "#d62728"),
        ("tszcuda_seq_create_run_destroy", "tszcuda\nseq create+run+destroy", "#ff9896"),
        ("classy_seq_fixed_profile", "classy seq\nfixed profile", "#1f77b4"),
        ("classy_seq_varying_profile", "classy seq\nvarying profile", "#9467bd"),
        ("classy_seq_varying_grad", "classy seq\nvarying + grad", "#8c564b"),
        ("classy_seq_full_cl_yy", "classy seq\nfull cl_yy", "#aec7e8"),
    ]
    for key, label, color in seq_items:
        if key in results and "median_ms" in results[key]:
            labels.append(label)
            medians.append(results[key]["median_ms"])
            colors.append(color)

    batch_key = next((k for k in results if k.startswith("classy_vmap_x")), None)
    batch_per = None
    if batch_key:
        batch_per = results[batch_key]["per_eval_amortized_ms"]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    ax = axes[0]
    y = np.arange(len(labels))
    ax.barh(y, medians, color=colors)
    ax.set_yticks(y, labels, fontsize=9)
    ax.set_xlabel("Median latency per sequential call (ms)")
    ax.set_title("Sequential evaluation (MCMC-relevant)")
    ax.grid(True, axis="x", alpha=0.3)

    ax = axes[1]
    if batch_key:
        bsize = results[batch_key]["batch_size"]
        total = results[batch_key]["total_median_ms"]
        ax.bar(
            ["batch total", "amortized\n(NOT MCMC)", "best seq\nvarying profile"],
            [total, batch_per, results["classy_seq_varying_profile"]["median_ms"]],
            color=["#2ca02c", "#98df8a", "#9467bd"],
        )
        ax.set_ylabel("ms")
        ax.set_title(f"Batched vmap×{bsize} vs sequential varying profile")
        ax.grid(True, axis="y", alpha=0.3)
    else:
        ax.axis("off")

    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=200, bbox_inches="tight")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--lib", default="build/libtszcuda.so")
    p.add_argument("--out", default="bench/results/timing_experiments.json")
    p.add_argument("--plot", default="bench/results/timing_experiments.png")
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--runs", type=int, default=50)
    p.add_argument("--batch-size", type=int, default=32)
    args = p.parse_args()

    data = np.load(args.data)
    lib = load_lib(Path(args.lib))
    params, grids, tables, arrays = make_args(data)

    import classy_szlite as csl

    cosmo = csl.CosmoParams(
        omega_b=0.02242, omega_cdm=0.11933, H0=67.66,
        tau_reio=0.0544, ln10_10_As=3.047, n_s=0.9665,
    )

    results = {
        "methodology": {
            "sequential": "one evaluation completes before the next starts; block_until_ready / cuda sync",
            "batched": "vmap over a pre-set profile grid; amortized ms/eval is not MCMC step latency",
            "n_warmup": args.warmup,
            "n_runs": args.runs,
            "batch_size": args.batch_size,
        },
    }
    results.update(bench_tszcuda(lib, params, grids, tables, grids.n_ell, args.warmup, args.runs))
    results.update(bench_classy(cosmo, arrays["ell"], args.warmup, args.runs, args.batch_size))

    # derived comparisons
    if "classy_seq_varying_profile" in results and "tszcuda_seq_fixed_yell" in results:
        csl_v = results["classy_seq_varying_profile"]["median_ms"]
        cuda_i = results["tszcuda_seq_fixed_yell"]["median_ms"]
        results["comparison"] = {
            "classy_varying_over_tszcuda_integration_only": csl_v / cuda_i,
            "note": (
                "tszcuda fixed-y_ell is a lower bound; classy varying profile is "
                "closer to profile MCMC sequential cost"
            ),
        }

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        json.dump(results, f, indent=2)

    plot_results(results, Path(args.plot))
    print(json.dumps(results, indent=2))
    print(f"\nWrote {out}")
    print(f"Wrote {args.plot}")


if __name__ == "__main__":
    main()
