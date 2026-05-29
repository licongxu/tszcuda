#!/usr/bin/env python3
"""Debug tszcuda NaN: compare classy vs hmfast export tables."""
from __future__ import annotations

import argparse
import ctypes
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from benchmark import TszCudaHandle, load_lib, make_args


def check_npz(path: Path, label: str) -> None:
    d = np.load(path)
    print(f"\n=== {label}: {path} ===")
    for k in sorted(d.files):
        if d[k].dtype == object or k in ("fft_n", "fft_n_half", "hm_consistency"):
            continue
        a = np.asarray(d[k], dtype=np.float64)
        print(f"  {k:12s} shape={str(a.shape):12s} finite={np.isfinite(a).all()} "
              f"min={a.min():.4e} max={a.max():.4e}")


def run_cuda(path: Path, libpath: Path) -> None:
    data = np.load(path)
    lib = load_lib(libpath)
    params, grids, tables, arrays = make_args(data)
    if "hm_consistency" in data.files:
        params.hm_consistency = int(data["hm_consistency"])
    err = ctypes.create_string_buffer(512)
    handle = ctypes.POINTER(TszCudaHandle)()
    rc = lib.tszcuda_create(
        ctypes.byref(params), ctypes.byref(grids), ctypes.byref(tables),
        ctypes.byref(handle), err, 512,
    )
    print(f"\nrun_cuda({path.name}): create rc={rc} err={err.value}")
    n = len(arrays["ell"])
    cl1h = np.zeros(n)
    cl2h = np.zeros(n)
    rc = lib.tszcuda_run(
        handle,
        cl1h.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        cl2h.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        err, 512,
    )
    print(f"  run rc={rc} err={err.value}")
    print(f"  cl1h finite={np.isfinite(cl1h).all()} first5={cl1h[:5]}")
    print(f"  cl2h finite={np.isfinite(cl2h).all()} first5={cl2h[:5]}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--classy-ref", required=True)
    p.add_argument("--hmfast-ref", required=True)
    p.add_argument("--lib", required=True)
    args = p.parse_args()

    check_npz(Path(args.classy_ref), "classy export")
    check_npz(Path(args.hmfast_ref), "hmfast export")
    run_cuda(Path(args.hmfast_ref), Path(args.lib))
    run_cuda(Path(args.classy_ref), Path(args.lib))


if __name__ == "__main__":
    main()
