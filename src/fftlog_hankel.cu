#include "tszcuda_internal.cuh"

namespace tszcuda {

int build_fftlog_plan(const tszcuda_tables* tables, const double* x_host, int nin, int batch,
                      FftLogHankelPlan* plan, char* err, size_t err_len) {
  if (!plan || !tables || !x_host || nin < 2 || batch < 1) {
    set_err(err, err_len, "invalid FFTLog plan args");
    return -1;
  }
  if (!tables->fft_k || !tables->fft_xfac || !tables->fft_yfac || !tables->fft_u_re ||
      !tables->fft_u_im || tables->fft_n < nin || tables->fft_n_half <= 0) {
    set_err(err, err_len, "missing mcfit FFTLog tables (re-export ref.npz)");
    return -1;
  }

  plan->nin = nin;
  plan->batch = batch;
  plan->n = tables->fft_n;
  {
    const int npad = plan->n - plan->nin;
    plan->pad_left_in = npad / 2;
    plan->pad_left_out = npad - npad / 2;
  }
  plan->y.assign(tables->fft_k, tables->fft_k + nin);
  plan->xfac.assign(tables->fft_xfac, tables->fft_xfac + nin);
  plan->yfac.assign(tables->fft_yfac, tables->fft_yfac + nin);

  TSZCUDA_CHECK_FFT(cufftPlan1d(&plan->plan_r2c, plan->n, CUFFT_D2Z, batch), err, err_len);
  TSZCUDA_CHECK_FFT(cufftPlan1d(&plan->plan_c2r, plan->n, CUFFT_Z2D, batch), err, err_len);
  TSZCUDA_CHECK(cudaMalloc(&plan->d_u_re, tables->fft_n_half * sizeof(double)), err, err_len);
  TSZCUDA_CHECK(cudaMalloc(&plan->d_u_im, tables->fft_n_half * sizeof(double)), err, err_len);
  TSZCUDA_CHECK(cudaMalloc(&plan->d_x, nin * sizeof(double)), err, err_len);
  TSZCUDA_CHECK(cudaMalloc(&plan->d_xfac, nin * sizeof(double)), err, err_len);
  TSZCUDA_CHECK(cudaMalloc(&plan->d_yfac, nin * sizeof(double)), err, err_len);
  TSZCUDA_CHECK(cudaMalloc(&plan->d_f, static_cast<size_t>(batch) * plan->n * sizeof(double)), err,
                err_len);
  TSZCUDA_CHECK(cudaMalloc(&plan->d_freq,
                           static_cast<size_t>(batch) * (plan->n / 2 + 1) *
                               sizeof(cufftDoubleComplex)),
                err, err_len);

  TSZCUDA_CHECK(cudaMemcpy(plan->d_u_re, tables->fft_u_re, tables->fft_n_half * sizeof(double),
                           cudaMemcpyHostToDevice),
                err, err_len);
  TSZCUDA_CHECK(cudaMemcpy(plan->d_u_im, tables->fft_u_im, tables->fft_n_half * sizeof(double),
                           cudaMemcpyHostToDevice),
                err, err_len);
  TSZCUDA_CHECK(cudaMemcpy(plan->d_x, x_host, nin * sizeof(double), cudaMemcpyHostToDevice), err,
                err_len);
  TSZCUDA_CHECK(cudaMemcpy(plan->d_xfac, plan->xfac.data(), nin * sizeof(double),
                           cudaMemcpyHostToDevice),
                err, err_len);
  TSZCUDA_CHECK(cudaMemcpy(plan->d_yfac, plan->yfac.data(), nin * sizeof(double),
                           cudaMemcpyHostToDevice),
                err, err_len);
  return 0;
}

void destroy_fftlog_plan(FftLogHankelPlan* plan) {
  if (!plan) return;
  if (plan->plan_r2c) cufftDestroy(plan->plan_r2c);
  if (plan->plan_c2r) cufftDestroy(plan->plan_c2r);
  cudaFree(plan->d_u_re);
  cudaFree(plan->d_u_im);
  cudaFree(plan->d_x);
  cudaFree(plan->d_xfac);
  cudaFree(plan->d_yfac);
  cudaFree(plan->d_f);
  cudaFree(plan->d_freq);
  *plan = {};
}

__global__ void prepare_hankel_input_kernel(
    const double* __restrict__ pe, const double* __restrict__ x,
    const double* __restrict__ xfac, int n_x, int n_m, int n_z, int n_fft, int pad_left_in,
    double* __restrict__ f_padded) {
  const int b = blockIdx.x * blockDim.x + threadIdx.x;
  const int batch = n_m * n_z;
  if (b >= batch) return;
  const int base_pe = (b / n_z) * n_z + (b % n_z);
  double* row = f_padded + static_cast<size_t>(b) * n_fft;
  for (int ix = 0; ix < n_fft; ++ix) row[ix] = 0.0;
  for (int ix = 0; ix < n_x; ++ix) {
    const double integrand = pe[static_cast<size_t>(ix) * batch + base_pe] * sqrt(x[ix]);
    row[pad_left_in + ix] = xfac[ix] * integrand;
  }
}

__global__ void apply_mellin_kernel(cufftDoubleComplex* __restrict__ freq,
                                    const double* __restrict__ u_re,
                                    const double* __restrict__ u_im, int n_fft, int batch) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int n_half = n_fft / 2 + 1;
  if (idx >= batch * n_half) return;
  const int m = idx % n_half;
  cufftDoubleComplex& c = freq[idx];
  const double re = c.x * u_re[m] - c.y * u_im[m];
  const double im = c.x * u_im[m] + c.y * u_re[m];
  /* mcfit uses numpy hfft, which satisfies hfft(g)/N == irfft(conj(g)). */
  c.x = re;
  c.y = -im;
}

__global__ void finalize_hankel_kernel(const double* __restrict__ g_time,
                                       const double* __restrict__ yfac, int nin, int n_fft,
                                       int pad_left_out, int batch, double* __restrict__ u_k_out) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= batch * nin) return;
  const int ik = idx / batch;
  const int b = idx % batch;
  u_k_out[static_cast<size_t>(ik) * batch + b] =
      g_time[static_cast<size_t>(b) * n_fft + pad_left_out + ik] /
      static_cast<double>(n_fft) * yfac[ik];
}

int fftlog_hankel_execute(FftLogHankelPlan* plan, const double* d_pe, int n_m, int n_z,
                          double* d_u_k, cudaStream_t stream, char* err, size_t err_len) {
  const int batch = n_m * n_z;
  const int n_fft = plan->n;
  const int n_half = n_fft / 2 + 1;
  const int tpb = 256;

  prepare_hankel_input_kernel<<<(batch + tpb - 1) / tpb, tpb, 0, stream>>>(
      d_pe, plan->d_x, plan->d_xfac, plan->nin, n_m, n_z, n_fft, plan->pad_left_in,
      plan->d_f);
  TSZCUDA_CHECK_FFT(cufftSetStream(plan->plan_r2c, stream), err, err_len);
  TSZCUDA_CHECK_FFT(cufftSetStream(plan->plan_c2r, stream), err, err_len);
  TSZCUDA_CHECK_FFT(cufftExecD2Z(plan->plan_r2c, plan->d_f, plan->d_freq), err, err_len);
  apply_mellin_kernel<<<(batch * n_half + tpb - 1) / tpb, tpb, 0, stream>>>(
      plan->d_freq, plan->d_u_re, plan->d_u_im, n_fft, batch);
  TSZCUDA_CHECK_FFT(cufftExecZ2D(plan->plan_c2r, plan->d_freq, plan->d_f), err, err_len);
  finalize_hankel_kernel<<<(batch * plan->nin + tpb - 1) / tpb, tpb, 0, stream>>>(
      plan->d_f, plan->d_yfac, plan->nin, n_fft, plan->pad_left_out, batch, d_u_k);
  return 0;
}

__global__ void u_ell_native_kernel(
    const double* __restrict__ k_native, const double* __restrict__ u_k,
    const double* __restrict__ r_delta_native, const double* __restrict__ d_a,
    const double* __restrict__ z, double B, int n_k, int n_m, int n_z,
    double* __restrict__ u_ell) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int batch = n_m * n_z;
  if (idx >= n_k * batch) return;
  const int ik = idx / batch;
  const int b = idx % batch;
  const int iz = b % n_z;
  const int im = b / n_z;
  const double rd = r_delta_native[im * n_z + iz] / cbrt(B);
  const double zi = z[iz];
  const double ell_delta = d_a[iz] / rd;
  const double pref = (1.0 + zi) * 4.0 * kPi * rd * kMpcOverM / (ell_delta * ell_delta);
  const double uk = u_k[static_cast<size_t>(ik) * batch + b];
  u_ell[static_cast<size_t>(ik) * batch + b] = pref * uk * sqrt(kPi / (2.0 * k_native[ik]));
}

void u_ell_native_launch(const double* d_k_native, const double* d_u_k, const double* d_rdelta,
                         const double* d_da, const double* d_z, double B, int n_k, int n_m,
                         int n_z, double* d_u_ell, cudaStream_t stream) {
  const int tpb = 256;
  const int total = n_k * n_m * n_z;
  u_ell_native_kernel<<<(total + tpb - 1) / tpb, tpb, 0, stream>>>(
      d_k_native, d_u_k, d_rdelta, d_da, d_z, B, n_k, n_m, n_z, d_u_ell);
}

}  // namespace tszcuda
