#include "tszcuda.h"
#include "tszcuda_internal.cuh"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <string>
#include <vector>

namespace tszcuda {
thread_local std::string g_last_error;
void set_last_error(const std::string& msg) { g_last_error = msg; }
}  // namespace tszcuda

using tszcuda::set_err;

static int alloc_context_buffers(tszcuda::TszCudaContext* ctx, char* err, size_t err_len) {
  const int batch = ctx->nm * ctx->nz;
  TSZCUDA_CHECK(cudaMalloc(&ctx->d_x, ctx->nx * sizeof(double)), err, err_len);
  TSZCUDA_CHECK(cudaMalloc(&ctx->d_z, ctx->nz * sizeof(double)), err, err_len);
  TSZCUDA_CHECK(cudaMalloc(&ctx->d_ell, ctx->nell * sizeof(double)), err, err_len);
  TSZCUDA_CHECK(cudaMalloc(&ctx->d_rdelta, batch * sizeof(double)), err, err_len);
  TSZCUDA_CHECK(cudaMalloc(&ctx->d_r500, batch * sizeof(double)), err, err_len);
  TSZCUDA_CHECK(cudaMalloc(&ctx->d_m500, batch * sizeof(double)), err, err_len);
  TSZCUDA_CHECK(cudaMalloc(&ctx->d_H, ctx->nz * sizeof(double)), err, err_len);
  TSZCUDA_CHECK(cudaMalloc(&ctx->d_da, ctx->nz * sizeof(double)), err, err_len);
  TSZCUDA_CHECK(cudaMalloc(&ctx->d_knat, ctx->hplan.nin * sizeof(double)), err, err_len);
  TSZCUDA_CHECK(cudaMalloc(&ctx->d_logm_w, ctx->nm * sizeof(double)), err, err_len);
  TSZCUDA_CHECK(cudaMalloc(&ctx->d_dndlnm, batch * sizeof(double)), err, err_len);
  TSZCUDA_CHECK(cudaMalloc(&ctx->d_bias, batch * sizeof(double)), err, err_len);
  TSZCUDA_CHECK(cudaMalloc(&ctx->d_n_min, ctx->nz * sizeof(double)), err, err_len);
  TSZCUDA_CHECK(cudaMalloc(&ctx->d_b1_min, ctx->nz * sizeof(double)), err, err_len);
  TSZCUDA_CHECK(cudaMalloc(&ctx->d_kernel, ctx->nz * sizeof(double)), err, err_len);
  TSZCUDA_CHECK(cudaMalloc(&ctx->d_comov, ctx->nz * sizeof(double)), err, err_len);
  TSZCUDA_CHECK(cudaMalloc(&ctx->d_pk_k_h, ctx->n_pk * sizeof(double)), err, err_len);
  TSZCUDA_CHECK(cudaMalloc(&ctx->d_pk_lin, ctx->nz * ctx->n_pk * sizeof(double)), err, err_len);
  TSZCUDA_CHECK(cudaMalloc(&ctx->d_pe, ctx->nx * batch * sizeof(double)), err, err_len);
  TSZCUDA_CHECK(cudaMalloc(&ctx->d_u_k, ctx->hplan.nin * batch * sizeof(double)), err, err_len);
  TSZCUDA_CHECK(cudaMalloc(&ctx->d_u_ell, ctx->hplan.nin * batch * sizeof(double)), err, err_len);
  TSZCUDA_CHECK(cudaMalloc(&ctx->d_ell_delta, batch * sizeof(double)), err, err_len);
  TSZCUDA_CHECK(cudaMalloc(&ctx->d_pk1h_z, ctx->nz * ctx->nell * sizeof(double)), err, err_len);
  TSZCUDA_CHECK(cudaMalloc(&ctx->d_pk2h_z, ctx->nz * ctx->nell * sizeof(double)), err, err_len);
  TSZCUDA_CHECK(cudaMalloc(&ctx->d_cl1h, ctx->nell * sizeof(double)), err, err_len);
  TSZCUDA_CHECK(cudaMalloc(&ctx->d_cl2h, ctx->nell * sizeof(double)), err, err_len);
  if (ctx->params.classy_mode) {
    TSZCUDA_CHECK(cudaMalloc(&ctx->d_y_ell, ctx->nell * ctx->nm * ctx->nz * sizeof(double)), err,
                  err_len);
  }
  return 0;
}

int tszcuda::context_upload_static(TszCudaContext* ctx, const tszcuda_grids* grids,
                                   const tszcuda_tables* tables, char* err, size_t err_len) {
  const int batch = ctx->nm * ctx->nz;
  TSZCUDA_CHECK(cudaMemcpy(ctx->d_x, grids->x, ctx->nx * sizeof(double), cudaMemcpyHostToDevice),
                err, err_len);
  TSZCUDA_CHECK(cudaMemcpy(ctx->d_z, grids->z, ctx->nz * sizeof(double), cudaMemcpyHostToDevice),
                err, err_len);
  TSZCUDA_CHECK(cudaMemcpy(ctx->d_ell, grids->ell, ctx->nell * sizeof(double),
                           cudaMemcpyHostToDevice),
                err, err_len);
  TSZCUDA_CHECK(cudaMemcpy(ctx->d_logm_w, grids->logm_w, ctx->nm * sizeof(double),
                           cudaMemcpyHostToDevice),
                err, err_len);
  TSZCUDA_CHECK(cudaMemcpy(ctx->d_rdelta, tables->r_delta, batch * sizeof(double),
                           cudaMemcpyHostToDevice),
                err, err_len);
  TSZCUDA_CHECK(cudaMemcpy(ctx->d_r500, tables->r_500c, batch * sizeof(double),
                           cudaMemcpyHostToDevice),
                err, err_len);
  TSZCUDA_CHECK(cudaMemcpy(ctx->d_m500, tables->m500c, batch * sizeof(double),
                           cudaMemcpyHostToDevice),
                err, err_len);
  TSZCUDA_CHECK(cudaMemcpy(ctx->d_H, tables->H, ctx->nz * sizeof(double), cudaMemcpyHostToDevice),
                err, err_len);
  TSZCUDA_CHECK(cudaMemcpy(ctx->d_da, tables->d_a, ctx->nz * sizeof(double), cudaMemcpyHostToDevice),
                err, err_len);
  TSZCUDA_CHECK(cudaMemcpy(ctx->d_knat, ctx->hplan.y.data(), ctx->hplan.nin * sizeof(double),
                           cudaMemcpyHostToDevice),
                err, err_len);
  TSZCUDA_CHECK(cudaMemcpy(ctx->d_dndlnm, tables->dndlnm, batch * sizeof(double),
                           cudaMemcpyHostToDevice),
                err, err_len);
  TSZCUDA_CHECK(cudaMemcpy(ctx->d_bias, tables->bias, batch * sizeof(double),
                           cudaMemcpyHostToDevice),
                err, err_len);
  TSZCUDA_CHECK(cudaMemcpy(ctx->d_n_min, tables->n_min, ctx->nz * sizeof(double),
                           cudaMemcpyHostToDevice),
                err, err_len);
  TSZCUDA_CHECK(cudaMemcpy(ctx->d_b1_min, tables->b1_min, ctx->nz * sizeof(double),
                           cudaMemcpyHostToDevice),
                err, err_len);
  TSZCUDA_CHECK(cudaMemcpy(ctx->d_kernel, tables->kernel, ctx->nz * sizeof(double),
                           cudaMemcpyHostToDevice),
                err, err_len);
  TSZCUDA_CHECK(cudaMemcpy(ctx->d_comov, tables->comov_vol, ctx->nz * sizeof(double),
                           cudaMemcpyHostToDevice),
                err, err_len);
  TSZCUDA_CHECK(cudaMemcpy(ctx->d_pk_k_h, tables->pk_k_h, ctx->n_pk * sizeof(double),
                           cudaMemcpyHostToDevice),
                err, err_len);
  TSZCUDA_CHECK(cudaMemcpy(ctx->d_pk_lin, tables->pk_lin, ctx->nz * ctx->n_pk * sizeof(double),
                           cudaMemcpyHostToDevice),
                err, err_len);
  TSZCUDA_CHECK(cudaMemcpy(ctx->d_ell_delta, tables->ell_delta, batch * sizeof(double),
                           cudaMemcpyHostToDevice),
                err, err_len);
  if (ctx->params.classy_mode && tables->y_ell) {
    TSZCUDA_CHECK(cudaMemcpy(ctx->d_y_ell, tables->y_ell,
                             static_cast<size_t>(ctx->nell) * ctx->nm * ctx->nz * sizeof(double),
                             cudaMemcpyHostToDevice),
                  err, err_len);
  }
  return 0;
}

int tszcuda::context_run_gpu(TszCudaContext* ctx, char* err, size_t err_len) {
  if (ctx->params.classy_mode && ctx->d_y_ell) {
    cl_integrate_launch(ctx, err, err_len);
    return 0;
  }
  const auto& p = ctx->params;
  gnfw_pe_launch(ctx->d_x, ctx->d_z, ctx->d_rdelta, ctx->d_r500, ctx->d_m500, ctx->d_H, p.H0,
                 p.P0, p.c500, p.alpha, p.beta, p.gamma, p.B, ctx->nx, ctx->nm, ctx->nz,
                 ctx->d_pe, ctx->stream);
  if (fftlog_hankel_execute(&ctx->hplan, ctx->d_pe, ctx->nm, ctx->nz, ctx->d_u_k, ctx->stream, err,
                            err_len) != 0)
    return -1;
  u_ell_native_launch(ctx->d_knat, ctx->d_u_k, ctx->d_rdelta, ctx->d_da, ctx->d_z, p.B,
                      ctx->hplan.nin, ctx->nm, ctx->nz, ctx->d_u_ell, ctx->stream);
  cl_integrate_launch(ctx, err, err_len);
  return 0;
}

int tszcuda::context_build_graph(TszCudaContext* ctx, char* err, size_t err_len) {
  TSZCUDA_CHECK(cudaStreamBeginCapture(ctx->stream, cudaStreamCaptureModeGlobal), err, err_len);
  if (context_run_gpu(ctx, err, err_len) != 0) return -1;
  TSZCUDA_CHECK(cudaStreamEndCapture(ctx->stream, &ctx->graph), err, err_len);
  TSZCUDA_CHECK(cudaGraphInstantiate(&ctx->graph_exec, ctx->graph, nullptr, nullptr, 0), err,
                err_len);
  ctx->graph_ready = 1;
  return 0;
}

void tszcuda::context_destroy(TszCudaContext* ctx) {
  if (!ctx) return;
  if (ctx->graph_exec) cudaGraphExecDestroy(ctx->graph_exec);
  if (ctx->graph) cudaGraphDestroy(ctx->graph);
  if (ctx->stream) cudaStreamDestroy(ctx->stream);
  destroy_fftlog_plan(&ctx->hplan);
  cudaFree(ctx->d_x);
  cudaFree(ctx->d_z);
  cudaFree(ctx->d_ell);
  cudaFree(ctx->d_rdelta);
  cudaFree(ctx->d_r500);
  cudaFree(ctx->d_m500);
  cudaFree(ctx->d_H);
  cudaFree(ctx->d_da);
  cudaFree(ctx->d_knat);
  cudaFree(ctx->d_logm_w);
  cudaFree(ctx->d_dndlnm);
  cudaFree(ctx->d_bias);
  cudaFree(ctx->d_n_min);
  cudaFree(ctx->d_b1_min);
  cudaFree(ctx->d_kernel);
  cudaFree(ctx->d_comov);
  cudaFree(ctx->d_pk_k_h);
  cudaFree(ctx->d_pk_lin);
  cudaFree(ctx->d_ell_delta);
  cudaFree(ctx->d_pe);
  cudaFree(ctx->d_u_k);
  cudaFree(ctx->d_u_ell);
  cudaFree(ctx->d_y_ell);
  cudaFree(ctx->d_pk1h_z);
  cudaFree(ctx->d_pk2h_z);
  cudaFree(ctx->d_cl1h);
  cudaFree(ctx->d_cl2h);
  delete ctx;
}

extern "C" {

struct tszcuda_handle {
  tszcuda::TszCudaContext* ctx;
  double compile_ms;
};

void tszcuda_last_error(char* buf, size_t len) {
  if (!buf || len == 0) return;
  std::strncpy(buf, tszcuda::g_last_error.c_str(), len - 1);
  buf[len - 1] = '\0';
}

int tszcuda_create(const tszcuda_gnfw_params* params, const tszcuda_grids* grids,
                   const tszcuda_tables* tables, tszcuda_handle** out, char* err, size_t err_len) {
  if (!params || !grids || !tables || !out) {
    set_err(err, err_len, "null argument");
    return -1;
  }
  const auto t0 = std::chrono::steady_clock::now();
  auto* h = new tszcuda_handle{};
  h->ctx = new tszcuda::TszCudaContext{};
  h->ctx->params = *params;
  h->ctx->nx = grids->n_x;
  h->ctx->nm = grids->n_m;
  h->ctx->nz = grids->n_z;
  h->ctx->nell = grids->n_ell;
  h->ctx->n_pk = grids->n_pk;

  TSZCUDA_CHECK(cudaStreamCreate(&h->ctx->stream), err, err_len);
  if (!tables->y_ell) {
    if (tszcuda::build_fftlog_plan(tables, grids->x, h->ctx->nx, h->ctx->nm * h->ctx->nz,
                                   &h->ctx->hplan, err, err_len) != 0) {
      tszcuda::context_destroy(h->ctx);
      delete h;
      return -1;
    }
  } else {
    h->ctx->params.classy_mode = 1;
  }
  if (alloc_context_buffers(h->ctx, err, err_len) != 0) {
    tszcuda::context_destroy(h->ctx);
    delete h;
    return -1;
  }
  if (tszcuda::context_upload_static(h->ctx, grids, tables, err, err_len) != 0) {
    tszcuda::context_destroy(h->ctx);
    delete h;
    return -1;
  }
  if (tszcuda::context_build_graph(h->ctx, err, err_len) != 0) {
    tszcuda::context_destroy(h->ctx);
    delete h;
    return -1;
  }
  const auto t1 = std::chrono::steady_clock::now();
  h->compile_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
  *out = h;
  return 0;
}

void tszcuda_destroy(tszcuda_handle* handle) {
  if (!handle) return;
  tszcuda::context_destroy(handle->ctx);
  delete handle;
}

int tszcuda_run(tszcuda_handle* handle, double* cl_1h_out, double* cl_2h_out, char* err,
                size_t err_len) {
  if (!handle || !handle->ctx || !cl_1h_out || !cl_2h_out) {
    set_err(err, err_len, "null argument");
    return -1;
  }
  auto* ctx = handle->ctx;
  if (ctx->graph_ready) {
    TSZCUDA_CHECK(cudaGraphLaunch(ctx->graph_exec, ctx->stream), err, err_len);
  } else if (tszcuda::context_run_gpu(ctx, err, err_len) != 0) {
    return -1;
  }
  TSZCUDA_CHECK(cudaMemcpyAsync(cl_1h_out, ctx->d_cl1h, ctx->nell * sizeof(double),
                                cudaMemcpyDeviceToHost, ctx->stream),
                err, err_len);
  TSZCUDA_CHECK(cudaMemcpyAsync(cl_2h_out, ctx->d_cl2h, ctx->nell * sizeof(double),
                                cudaMemcpyDeviceToHost, ctx->stream),
                err, err_len);
  TSZCUDA_CHECK(cudaStreamSynchronize(ctx->stream), err, err_len);
  return 0;
}

int tszcuda_compute(const tszcuda_gnfw_params* params, const tszcuda_grids* grids,
                    const tszcuda_tables* tables, double* cl_1h_out, double* cl_2h_out,
                    tszcuda_timing* timing_out, int n_warmup, int n_runs, char* err,
                    size_t err_len) {
  tszcuda_handle* handle = nullptr;
  if (tszcuda_create(params, grids, tables, &handle, err, err_len) != 0) return -1;

  for (int i = 0; i < n_warmup; ++i) {
    if (tszcuda_run(handle, cl_1h_out, cl_2h_out, err, err_len) != 0) {
      tszcuda_destroy(handle);
      return -1;
    }
  }

  std::vector<double> times;
  const int runs = n_runs > 0 ? n_runs : 1;
  for (int r = 0; r < runs; ++r) {
    const auto t0 = std::chrono::steady_clock::now();
    if (tszcuda_run(handle, cl_1h_out, cl_2h_out, err, err_len) != 0) {
      tszcuda_destroy(handle);
      return -1;
    }
    const auto t1 = std::chrono::steady_clock::now();
    times.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
  }

  if (timing_out) {
    std::sort(times.begin(), times.end());
    timing_out->cl_tot_median_ms = times[times.size() / 2];
    timing_out->cl_1h_median_ms = timing_out->cl_tot_median_ms;
    timing_out->cl_2h_median_ms = timing_out->cl_tot_median_ms;
    timing_out->n_runs = runs;
  }

  tszcuda_destroy(handle);
  return 0;
}

}  // extern "C"
