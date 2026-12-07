#include "xla/ffi/api/ffi.h"
#include <cuda_runtime_api.h>

namespace ffi = xla::ffi;
extern "C" int launch(int, int, int, float, void **, void *);

// This experimental binding is specialized to the D100 12-stage, 20 ms model.
static ffi::Error Score(cudaStream_t stream, ffi::RemainingArgs args,
                        ffi::Result<ffi::Buffer<ffi::F32>> result) {
  if (args.size() != 16)
    return ffi::Error::InvalidArgument("Expected 16 score inputs");
  void *buffers[17];
  for (int i = 0; i < 16; ++i) {
    auto buffer = args.get<ffi::Buffer<ffi::F32>>(i);
    if (!buffer.has_value())
      return ffi::Error::InvalidArgument("Expected float32 input");
    buffers[i] = buffer.value().typed_data();
  }
  buffers[16] = result->typed_data();
  auto dims = result->dimensions();
  if (dims.size() != 1 || (dims[0] != 4095 && dims[0] != 4096))
    return ffi::Error::InvalidArgument("Unexpected candidate count");
  int error = launch(dims[0], 12, 0, .02f, buffers, stream);
  return error ? ffi::Error::Internal(
                     cudaGetErrorString(static_cast<cudaError_t>(error)))
               : ffi::Error::Success();
}
XLA_FFI_DEFINE_HANDLER_SYMBOL(elesim_score, Score,
                              ffi::Ffi::Bind()
                                  .Ctx<ffi::PlatformStream<cudaStream_t>>()
                                  .RemainingArgs()
                                  .Ret<ffi::Buffer<ffi::F32>>());
