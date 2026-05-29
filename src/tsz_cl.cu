#include "tszcuda_internal.cuh"

namespace tszcuda {

/* Linear interpolation in x (legacy hmfast u_ell path). */
__device__ double interp1d_dev(double q, const double* xs, const double* ys, int n, int stride) {
  if (n < 2) return ys[0];
  int lo = 0;
  int hi = n;
  while (lo < hi) {
    const int mid = (lo + hi) >> 1;
    if (xs[mid] <= q)
      lo = mid + 1;
    else
      hi = mid;
  }
  int idx = lo - 1;
  if (idx < 0) idx = 0;
  if (idx > n - 2) idx = n - 2;
  const double t = (q - xs[idx]) / (xs[idx + 1] - xs[idx]);
  return ys[idx * stride] * (1.0 - t) + ys[(idx + 1) * stride] * t;
}

/* Log-log interpolation: linear in log(k) and log(P), matching classy_szlite cl_yy_1h_2h. */
__device__ double interp1d_loglog_dev(double q, const double* k, const double* pk, int n) {
  if (n < 2 || q <= 0.0) return (n > 0 && pk[0] > 0.0) ? pk[0] : 0.0;
  const double log_q = log(q);
  int lo = 0;
  int hi = n;
  while (lo < hi) {
    const int mid = (lo + hi) >> 1;
    if (log(k[mid]) <= log_q)
      lo = mid + 1;
    else
      hi = mid;
  }
  int idx = lo - 1;
  if (idx < 0) idx = 0;
  if (idx > n - 2) idx = n - 2;
  const double log_k0 = log(k[idx]);
  const double log_k1 = log(k[idx + 1]);
  const double t = (log_q - log_k0) / (log_k1 - log_k0);
  const double log_p0 = log(fmax(pk[idx], 1e-300));
  const double log_p1 = log(fmax(pk[idx + 1], 1e-300));
  return exp(log_p0 * (1.0 - t) + log_p1 * t);
}

__global__ void cl_pk_z_kernel(
    int nell, int nz, int nm, int nk, int n_pk, int hm_consistency, double B, double H0,
    double k_damp, const double* __restrict__ u_ell, const double* __restrict__ k_native,
    const double* __restrict__ ell, const double* __restrict__ z, const double* __restrict__ d_a,
    const double* __restrict__ ell_delta, const double* __restrict__ kernel_w,
    const double* __restrict__ logm_w, const double* __restrict__ dndlnm,
    const double* __restrict__ bias, const double* __restrict__ n_min,
    const double* __restrict__ b1_min, const double* __restrict__ pk_k_h,
    const double* __restrict__ pk_lin, double* __restrict__ pk1h_z,
    double* __restrict__ pk2h_z) {
  const int ie = blockIdx.x;
  const int iz = blockIdx.y;
  if (ie >= nell || iz >= nz) return;

  const double ell_val = ell[ie];
  const double da = d_a[iz];
  const double zi = z[iz];
  const double chi = da * (1.0 + zi);
  const double ki = (ell_val + 0.5) / chi;
  const double k1z = kernel_w[iz];
  const double h = H0 / 100.0;
  const int batch = nm * nz;

  double pk1h = 0.0;
  double I1 = 0.0;
  double u_min = 0.0;

  for (int im = 0; im < nm; ++im) {
    const int mz = im * nz + iz;
    const double q = ell_val / ell_delta[mz];
    const double u1 =
        interp1d_dev(q, k_native, u_ell + mz, nk, batch) * k1z;
    if (im == 0) u_min = u1;
    const double tw = logm_w[im] * dndlnm[mz];
    pk1h += u1 * u1 * tw;
    I1 += u1 * tw * bias[mz];
  }

  if (hm_consistency) {
    pk1h += n_min[iz] * u_min * u_min;
    I1 += b1_min[iz] * n_min[iz] * u_min;
  }

  double damping = 1.0;
  if (k_damp > 0.0) damping = 1.0 - exp(-(ki / k_damp) * (ki / k_damp));
  pk1h_z[iz * nell + ie] = pk1h * damping;

  const double plin =
      interp1d_dev(h * ki, pk_k_h, pk_lin + iz * n_pk, n_pk, 1) * pow(h, 6.0);
  pk2h_z[iz * nell + ie] = plin * I1 * I1;
}

/* classy_szlite path: y_ell already includes PREFAC_Y_E and (1+z)^2/chi^2. */
__global__ void cl_pk_z_yell_kernel(
    int nell, int nz, int nm, int n_pk, const double* __restrict__ y_ell,
    const double* __restrict__ ell, const double* __restrict__ z, const double* __restrict__ d_a,
    const double* __restrict__ logm_w, const double* __restrict__ dndlnm,
    const double* __restrict__ bias, const double* __restrict__ pk_k,
    const double* __restrict__ pk_lin, double* __restrict__ pk1h_z,
    double* __restrict__ pk2h_z) {
  const int ie = blockIdx.x;
  const int iz = blockIdx.y;
  if (ie >= nell || iz >= nz) return;

  const double ell_val = ell[ie];
  const double da = d_a[iz];
  const double zi = z[iz];
  const double chi = da * (1.0 + zi);
  const double ki = (ell_val + 0.5) / chi;

  double pk1h = 0.0;
  double I1 = 0.0;

  for (int im = 0; im < nm; ++im) {
    const int idx = ie * nm * nz + im * nz + iz;
    const double y = y_ell[idx];
    const int mz = im * nz + iz;
    const double tw = logm_w[im] * dndlnm[mz];
    pk1h += y * y * tw;
    I1 += y * tw * bias[mz];
  }

  pk1h_z[iz * nell + ie] = pk1h;

  const double plin = interp1d_loglog_dev(ki, pk_k, pk_lin + iz * n_pk, n_pk);
  pk2h_z[iz * nell + ie] = plin * I1 * I1;
}

__global__ void cl_trapz_z_kernel(int nell, int nz, const double* __restrict__ z,
                                  const double* __restrict__ comov,
                                  const double* __restrict__ pk_z, double* __restrict__ cl_out) {
  const int ie = blockIdx.x * blockDim.x + threadIdx.x;
  if (ie >= nell) return;
  double sum = 0.0;
  for (int iz = 1; iz < nz; ++iz) {
    const double dz = z[iz] - z[iz - 1];
    const double f0 = pk_z[(iz - 1) * nell + ie] * comov[iz - 1];
    const double f1 = pk_z[iz * nell + ie] * comov[iz];
    sum += 0.5 * (f0 + f1) * dz;
  }
  cl_out[ie] = sum;
}

void cl_integrate_launch(TszCudaContext* ctx, char* err, size_t err_len) {
  const int tpb = 256;
  dim3 grid(ctx->nell, ctx->nz);
  if (ctx->params.classy_mode && ctx->d_y_ell) {
    cl_pk_z_yell_kernel<<<grid, 1, 0, ctx->stream>>>(
        ctx->nell, ctx->nz, ctx->nm, ctx->n_pk, ctx->d_y_ell, ctx->d_ell, ctx->d_z, ctx->d_da,
        ctx->d_logm_w, ctx->d_dndlnm, ctx->d_bias, ctx->d_pk_k_h, ctx->d_pk_lin, ctx->d_pk1h_z,
        ctx->d_pk2h_z);
  } else {
    cl_pk_z_kernel<<<grid, 1, 0, ctx->stream>>>(
        ctx->nell, ctx->nz, ctx->nm, ctx->hplan.nin, ctx->n_pk, ctx->params.hm_consistency,
        ctx->params.B, ctx->params.H0, ctx->params.k_damp, ctx->d_u_ell, ctx->d_knat, ctx->d_ell,
        ctx->d_z, ctx->d_da, ctx->d_ell_delta, ctx->d_kernel, ctx->d_logm_w, ctx->d_dndlnm,
        ctx->d_bias, ctx->d_n_min, ctx->d_b1_min, ctx->d_pk_k_h, ctx->d_pk_lin, ctx->d_pk1h_z,
        ctx->d_pk2h_z);
  }
  cl_trapz_z_kernel<<<(ctx->nell + tpb - 1) / tpb, tpb, 0, ctx->stream>>>(
      ctx->nell, ctx->nz, ctx->d_z, ctx->d_comov, ctx->d_pk1h_z, ctx->d_cl1h);
  cl_trapz_z_kernel<<<(ctx->nell + tpb - 1) / tpb, tpb, 0, ctx->stream>>>(
      ctx->nell, ctx->nz, ctx->d_z, ctx->d_comov, ctx->d_pk2h_z, ctx->d_cl2h);
}

}  // namespace tszcuda
