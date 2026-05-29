#pragma once

#include "tszcuda.h"
#include "cuda_common.cuh"

#include <cuda_runtime.h>
#include <cufft.h>

#include <vector>

namespace tszcuda {

struct FftLogHankelPlan {
  int nin = 0;
  int n = 0;
  int batch = 0;
  /* mcfit zero-pads input at [pad_left_in : pad_left_in+nin) and unpads output
   * starting at pad_left_out (asymmetric when N - Nin is odd). */
  int pad_left_in = 0;
  int pad_left_out = 0;
  std::vector<double> y;
  std::vector<double> xfac;
  std::vector<double> yfac;
  cufftHandle plan_r2c = 0;
  cufftHandle plan_c2r = 0;
  double* d_u_re = nullptr;
  double* d_u_im = nullptr;
  double* d_x = nullptr;
  double* d_xfac = nullptr;
  double* d_yfac = nullptr;
  double* d_f = nullptr;
  cufftDoubleComplex* d_freq = nullptr;
};

struct TszCudaContext {
  tszcuda_gnfw_params params{};
  int nx = 0, nm = 0, nz = 0, nell = 0, n_pk = 0;
  FftLogHankelPlan hplan{};
  cudaStream_t stream = nullptr;
  cudaGraph_t graph = nullptr;
  cudaGraphExec_t graph_exec = nullptr;
  int graph_ready = 0;

  double *d_x = nullptr, *d_z = nullptr, *d_ell = nullptr;
  double *d_rdelta = nullptr, *d_r500 = nullptr, *d_m500 = nullptr, *d_H = nullptr;
  double *d_da = nullptr, *d_knat = nullptr;
  double *d_logm_w = nullptr, *d_dndlnm = nullptr, *d_bias = nullptr;
  double *d_n_min = nullptr, *d_b1_min = nullptr, *d_kernel = nullptr, *d_comov = nullptr;
  double *d_pk_k_h = nullptr, *d_pk_lin = nullptr, *d_ell_delta = nullptr;
  double *d_pe = nullptr, *d_u_k = nullptr, *d_u_ell = nullptr, *d_y_ell = nullptr;
  double *d_pk1h_z = nullptr, *d_pk2h_z = nullptr, *d_cl1h = nullptr, *d_cl2h = nullptr;
};

int build_fftlog_plan(const tszcuda_tables* tables, const double* x_host, int nin, int batch,
                      FftLogHankelPlan* plan, char* err, size_t err_len);
void destroy_fftlog_plan(FftLogHankelPlan* plan);

int fftlog_hankel_execute(FftLogHankelPlan* plan, const double* d_pe, int n_m, int n_z,
                          double* d_u_k, cudaStream_t stream, char* err, size_t err_len);

void gnfw_pe_launch(const double* d_x, const double* d_z, const double* d_rdelta,
                    const double* d_r500, const double* d_m500, const double* d_H, double H0,
                    double P0, double c500, double alpha, double beta, double gamma, double B,
                    int n_x, int n_m, int n_z, double* d_pe, cudaStream_t stream);

void u_ell_native_launch(const double* d_k_native, const double* d_u_k, const double* d_rdelta,
                         const double* d_da, const double* d_z, double B, int n_k, int n_m,
                         int n_z, double* d_u_ell, cudaStream_t stream);

void cl_integrate_launch(TszCudaContext* ctx, char* err, size_t err_len);

int context_upload_static(TszCudaContext* ctx, const tszcuda_grids* grids,
                          const tszcuda_tables* tables, char* err, size_t err_len);

int context_run_gpu(TszCudaContext* ctx, char* err, size_t err_len);

int context_build_graph(TszCudaContext* ctx, char* err, size_t err_len);

void context_destroy(TszCudaContext* ctx);

}  // namespace tszcuda
