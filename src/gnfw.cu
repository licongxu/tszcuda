#include "tszcuda_internal.cuh"

namespace tszcuda {

__global__ void gnfw_pe_kernel(
    const double* __restrict__ x, const double* __restrict__ z,
    const double* __restrict__ r_delta_native, const double* __restrict__ r_500c,
    const double* __restrict__ m500c, const double* __restrict__ H, double H0,
    double P0, double c500, double alpha, double beta, double gamma, double B, int n_x, int n_m,
    int n_z, double* __restrict__ pe) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int total = n_x * n_m * n_z;
  if (idx >= total) return;
  const int iz = idx % n_z;
  const int im = (idx / n_z) % n_m;
  const int ix = idx / (n_m * n_z);
  const double zi = z[iz];
  const double h = H0 / 100.0;
  const double Hz = H[iz];
  const double rd = r_delta_native[im * n_z + iz];
  const double r500 = r_500c[im * n_z + iz];
  const double m5 = m500c[im * n_z + iz];
  const double r_comoving = x[ix] * rd * (1.0 + zi);
  const double x500 = r_comoving / ((1.0 + zi) * r500);
  const double m500_tilde = m5 * h / B;
  const double P_500c = 1.65 * (h / 0.7) * (h / 0.7) * pow(Hz / H0, 8.0 / 3.0) *
                        pow(m500_tilde / (0.7 * 3.0e14), 2.0 / 3.0 + 0.12) *
                        pow(0.7 / h, 1.5);
  const double sx = c500 * x500;
  pe[idx] = P_500c * P0 * pow(sx, -gamma) * pow(1.0 + pow(sx, alpha), (gamma - beta) / alpha);
}

void gnfw_pe_launch(const double* d_x, const double* d_z, const double* d_rdelta,
                    const double* d_r500, const double* d_m500, const double* d_H, double H0,
                    double P0, double c500, double alpha, double beta, double gamma, double B,
                    int n_x, int n_m, int n_z, double* d_pe, cudaStream_t stream) {
  const int batch = n_x * n_m * n_z;
  const int tpb = 256;
  gnfw_pe_kernel<<<(batch + tpb - 1) / tpb, tpb, 0, stream>>>(
      d_x, d_z, d_rdelta, d_r500, d_m500, d_H, H0, P0, c500, alpha, beta, gamma, B, n_x, n_m,
      n_z, d_pe);
}

}  // namespace tszcuda
