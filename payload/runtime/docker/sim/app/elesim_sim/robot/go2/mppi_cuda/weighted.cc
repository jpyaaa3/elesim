// Single weighted rollout on the stream provided by XLA. No device changes.
#include "xla/ffi/api/ffi.h"
#include <cuda.h>
#include <cuda_runtime_api.h>
#include <mutex>
#include "weighted_image.h"

namespace ffi = xla::ffi;

static ffi::Error Weighted(cudaStream_t stream, ffi::RemainingArgs args,
                           ffi::Result<ffi::Buffer<ffi::F32>> result) {
  constexpr int sizes[] = {12, 12, 144, 48, 48, 1, 9, 9, 12, 1, 1, 4, 864, 288, 288, 144};
  if (args.size() != 16 || result->element_count() != 1)
    return ffi::Error::InvalidArgument("Expected one 12-stage MPPI rollout");
  void *p[17];
  for (int i = 0; i < 16; ++i) {
    auto input = args.get<ffi::Buffer<ffi::F32>>(i);
    if (!input.has_value() || input.value().element_count() != sizes[i])
      return ffi::Error::InvalidArgument("Invalid weighted MPPI input");
    p[i] = input.value().typed_data();
  }
  p[16] = result->typed_data();

  // The Sim process uses one CUDA context for the lifetime of its solver.
  static std::once_flag initialized;
  static CUcontext owner;
  static CUfunction function;
  CUcontext current;
  if (cuCtxGetCurrent(&current) != CUDA_SUCCESS || !current)
    return ffi::Error::Internal("No current CUDA context for weighted rollout");
  std::call_once(initialized, [current] {
    CUmodule module;
    if (cuModuleLoadData(&module, weighted_image) == CUDA_SUCCESS &&
        cuModuleGetFunction(&function, module, "kernel") == CUDA_SUCCESS)
      owner = current;
  });
  if (owner != current || !function)
    return ffi::Error::Internal("Weighted rollout unavailable for this CUDA context");
  int count = 1, horizon = 12, flags = 0;
  float dt = .02f;
  void *params[] = {&count, &horizon, &flags, &dt, &p[0], &p[1], &p[2], &p[3],
                    &p[4], &p[5], &p[6], &p[7], &p[8], &p[9], &p[11], &p[12],
                    &p[13], &p[14], &p[15], &p[16]};
  if (cuLaunchKernel(function, 1, 1, 1, 32, 1, 1, 0, stream, params, nullptr) != CUDA_SUCCESS)
    return ffi::Error::Internal("Weighted rollout launch failed");
  return ffi::Error::Success();
}

XLA_FFI_DEFINE_HANDLER_SYMBOL(elesim_weighted, Weighted,
                              ffi::Ffi::Bind()
                                  .Ctx<ffi::PlatformStream<cudaStream_t>>()
                                  .RemainingArgs()
                                  .Ret<ffi::Buffer<ffi::F32>>(),
                              {ffi::Traits::kCmdBufferCompatible});
