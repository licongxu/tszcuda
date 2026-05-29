#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* GNFW pressure profile parameters (Arnaud+2007 defaults). */
typedef struct {
  double P0;
  double c500;
  double alpha;
  double beta;
  double gamma;
  double B;
  double H0;
  int hm_consistency; /* 1 = apply counter-terms (classy_szlite uses 0) */
  int classy_mode;    /* 1 = classy_szlite: precomputed y_ell, pk in 1/Mpc */
  double k_damp;
} tszcuda_gnfw_params;

/* Static integration grids (lengths must match exported benchmark). */
typedef struct {
  int n_x;
  int n_m;
  int n_z;
  int n_ell;
  int n_pk; /* linear P(k) tabulation length per redshift slice */
  const double* x;       /* [n_x] dimensionless r/r_delta */
  const double* m;       /* [n_m] halo mass M_sun */
  const double* z;       /* [n_z] redshift */
  const double* ell;     /* [n_ell] multipole */
  const double* logm_w;  /* [n_m] trapezoid weights in ln M */
} tszcuda_grids;

/* Pre-tabulated halo-model / cosmology inputs (exported from classy_szlite). */
typedef struct {
  const double* dndlnm;    /* [n_m * n_z] */
  const double* bias;      /* [n_m * n_z] */
  const double* n_min;     /* [n_z] */
  const double* b1_min;    /* [n_z] */
  const double* kernel;    /* [n_z] unused when y_ell is set */
  const double* comov_vol; /* [n_z] dV/dz/dOmega = chi^2/Hz */
  const double* r_delta;   /* [n_m * n_z] Mpc physical (legacy GNFW path) */
  const double* r_500c;    /* [n_m * n_z] Mpc physical */
  const double* m500c;     /* [n_m * n_z] M_sun */
  const double* H;         /* [n_z] H(z) km/s/Mpc */
  const double* d_a;       /* [n_z] angular diameter distance Mpc */
  const double* pk_k_h;    /* [n_pk] k [1/Mpc] when classy_mode */
  const double* pk_lin;    /* [n_z * n_pk] P(k) [Mpc^3] when classy_mode */
  const double* ell_delta; /* [n_m * n_z] legacy GNFW path */
  const double* y_ell;     /* [n_ell * n_m * n_z] classy Compton-y; NULL = GNFW path */
  /* mcfit FFTLog Hankel (legacy GNFW path only; ignored when y_ell is set). */
  int fft_n;               /* padded convolution length N */
  int fft_n_half;          /* N/2 + 1 */
  const double* fft_k;     /* [n_x] output k grid (mcfit y) */
  const double* fft_xfac;  /* [n_x] */
  const double* fft_yfac;  /* [n_x] */
  const double* fft_u_re;  /* [fft_n_half] Mellin kernel real part */
  const double* fft_u_im;  /* [fft_n_half] Mellin kernel imag part */
} tszcuda_tables;

typedef struct {
  double cl_1h_median_ms;
  double cl_2h_median_ms;
  double cl_tot_median_ms;
  int n_runs;
} tszcuda_timing;

typedef struct tszcuda_handle tszcuda_handle;

/* Persistent JIT-like pipeline: create once, run many times (CUDA Graph replay). */
int tszcuda_create(const tszcuda_gnfw_params* params, const tszcuda_grids* grids,
                   const tszcuda_tables* tables, tszcuda_handle** out, char* err, size_t err_len);
void tszcuda_destroy(tszcuda_handle* handle);
int tszcuda_run(tszcuda_handle* handle, double* cl_1h_out, double* cl_2h_out, char* err,
                size_t err_len);

/* One-shot wrapper (create + warmup + benchmark runs + destroy). */
int tszcuda_compute(
    const tszcuda_gnfw_params* params,
    const tszcuda_grids* grids,
    const tszcuda_tables* tables,
    double* cl_1h_out,
    double* cl_2h_out,
    tszcuda_timing* timing_out,
    int n_warmup,
    int n_runs,
    char* err,
    size_t err_len);

void tszcuda_last_error(char* buf, size_t len);

#ifdef __cplusplus
}
#endif
