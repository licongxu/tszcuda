#!/usr/bin/env python3
"""Compare tszcuda vs hmfast reference at intermediate and final stages."""
from __future__ import annotations

import argparse
import ctypes
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from benchmark import (  # noqa: E402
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


def rel(a, b):
    d = np.maximum(np.abs(b), 1e-30)
    return np.abs(a - b) / d


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--lib", default="build/libtszcuda.so")
    args = p.parse_args()

    data = np.load(args.data)
    lib = load_lib(Path(args.lib))
    params, grids, tables, arrays = make_args(data)

    cl1h, cl2h = run_tszcuda(lib, params, grids, tables, len(arrays["ell"]))
    cl1h_ref = arrays["cl1h_ref"]
    cl2h_ref = arrays["cl2h_ref"]

    print("=== Final C_l ===")
    for name, a, b in [
        ("cl1h", cl1h, cl1h_ref),
        ("cl2h", cl2h, cl2h_ref),
        ("cl_tot", cl1h + cl2h, cl1h_ref + cl2h_ref),
    ]:
        r = rel(a, b)
        print(f"{name}: max_rel={r.max():.6e} mean_rel={r.mean():.6e} ratio={a.mean()/b.mean():.8f}")
        print(f"  cuda [{a.min():.6e}, {a.max():.6e}] ref [{b.min():.6e}, {b.max():.6e}]")

    print("\n=== Per-ell total rel err (worst 5) ===")
    rt = rel(cl1h + cl2h, cl1h_ref + cl2h_ref)
    ell = arrays["ell"]
    worst = np.argsort(rt)[-5:][::-1]
    for i in worst:
        print(f"  ell={ell[i]:.2f} rel={rt[i]:.6e} cuda={cl1h[i]+cl2h[i]:.6e} ref={cl1h_ref[i]+cl2h_ref[i]:.6e}")


if __name__ == "__main__":
    main()
