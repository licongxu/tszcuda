#pragma once

#include <cuda_runtime.h>
#include <cufft.h>
#include <cmath>
#include <cstring>
#include <string>

namespace tszcuda {

inline void set_err(char* err, size_t err_len, const std::string& msg) {
  if (err && err_len > 0) {
    std::strncpy(err, msg.c_str(), err_len - 1);
    err[err_len - 1] = '\0';
  }
}

#define TSZCUDA_CHECK(call, err, err_len)                                         \
  do {                                                                            \
    cudaError_t _e = (call);                                                      \
    if (_e != cudaSuccess) {                                                      \
      set_err((err), (err_len), std::string("CUDA: ") + cudaGetErrorString(_e));  \
      return -1;                                                                  \
    }                                                                             \
  } while (0)

#define TSZCUDA_CHECK_FFT(call, err, err_len)                                   \
  do {                                                                            \
    cufftResult _r = (call);                                                      \
    if (_r != CUFFT_SUCCESS) {                                                    \
      set_err((err), (err_len), std::string("cuFFT error code ") +                \
                                  std::to_string(static_cast<int>(_r)));          \
      return -1;                                                                  \
    }                                                                             \
  } while (0)

constexpr double kPi = 3.14159265358979323846;
constexpr double kMpcOverM = 3.085677581282e22; /* hmfast Const._Mpc_over_m_ */

}  // namespace tszcuda
