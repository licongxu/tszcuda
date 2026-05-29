# tszcuda

CUDA implementation of the tSZ angular power spectrum (1-halo + 2-halo), benchmarked against **classy_szlite** on GPU.

## Design

- **classy_szlite path (default)** — precomputed Compton-y profiles `y_ell` exported from classy; CUDA performs Limber integrals only (matches classy to machine precision).
- **Legacy GNFW path** — optional GNFW profile + FFTLog Hankel (hmfast-style; not used for correctness checks).

Cosmology / halo-model tables are exported once from classy_szlite so the reference is always the same pipeline.

## Build

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

Requires CUDA Toolkit with `nvcc`, `cudart`, and `cufft`.

## Benchmark vs classy_szlite (Orion, `cmbagent_env`)

```bash
chmod +x bench/run_orion.sh
./bench/run_orion.sh
```

Results land in `bench/results/benchmark.json`, `tszcuda_vs_classy_szlite.png`, and `timing_experiments.png`.

Local run (after installing classy_szlite and exporting reference data):

```bash
export CLASSY_SZLITE_DATA_DIR=/path/to/class_sz_data_directory
pip install -e /path/to/classy_szlite
python3 bench/export_classy_ref.py --out bench/results/ref.npz
python3 bench/benchmark.py --data bench/results/ref.npz --lib build/libtszcuda.so
python3 bench/compare_classy_szlite.py --data bench/results/ref.npz --lib build/libtszcuda.so
```

## Grid defaults

80 ℓ bins (10–10000), 200 mass bins (10¹⁰–3.5×10¹⁵ M☉), 100 redshift bins (geomspace 0.005–3), Arnaud10 GNFW with x_outSZ=4 (`ProfileParamsA10`, B=1.4).
