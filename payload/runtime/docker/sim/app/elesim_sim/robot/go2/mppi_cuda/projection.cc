// Batched force projection on the stream provided by XLA. No device changes.
#include "xla/ffi/api/ffi.h"
#include <cuda.h>
#include <cuda_runtime_api.h>
#include <mutex>
#include "projection_image.h"

namespace ffi = xla::ffi;

static ffi::Error Projection(cudaStream_t stream, ffi::RemainingArgs args,
                           ffi::Result<ffi::Buffer<ffi::F32>> result) {
  constexpr int sizes[] = {864, 4096 * 144, 48, 288, 288, 48, 48, 2};
  if (args.size() != 8 || result->element_count() != 4096 * 144)
    return ffi::Error::InvalidArgument("Expected a batch of 4096 12-stage MPPI trajectories");
  void *p[9];
  for (int i = 0; i < 8; ++i) {
    auto input = args.get<ffi::Buffer<ffi::F32>>(i);
    if (!input.has_value() || input.value().element_count() != sizes[i])
      return ffi::Error::InvalidArgument("Invalid projection MPPI input");
    p[i] = input.value().typed_data();
  }
  p[8] = result->typed_data();

  // The Sim process uses one CUDA context for the lifetime of its solver.
  static std::once_flag initialized;
  static CUcontext owner;
  static CUfunction function;
  CUcontext current;
  if (cuCtxGetCurrent(&current) != CUDA_SUCCESS || !current)
    return ffi::Error::Internal("No current CUDA context for projection rollout");
  std::call_once(initialized, [current] {
    CUmodule module;
    if (cuModuleLoadData(&module, projection_image) == CUDA_SUCCESS &&
        cuModuleGetFunction(&function, module, "kernel") == CUDA_SUCCESS)
      owner = current;
  });
  if (owner != current || !function)
    return ffi::Error::Internal("Projection rollout unavailable for this CUDA context");
  // 48 leg/stage pairs times 256 groups of 16 samples, four warps per block.
  void *params[] = {&p[0], &p[1], &p[2], &p[3], &p[4], &p[5], &p[6], &p[7], &p[8]};
  if (cuLaunchKernel(function, 3072, 1, 1, 128, 1, 1, 0, stream, params, nullptr) != CUDA_SUCCESS)
    return ffi::Error::Internal("Projection rollout launch failed");
  return ffi::Error::Success();
}

XLA_FFI_DEFINE_HANDLER_SYMBOL(elesim_projection, Projection,
                              ffi::Ffi::Bind()
                                  .Ctx<ffi::PlatformStream<cudaStream_t>>()
                                  .RemainingArgs()
                                  .Ret<ffi::Buffer<ffi::F32>>(),
                              {ffi::Traits::kCmdBufferCompatible});
