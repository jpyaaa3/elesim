#include "xla/ffi/api/ffi.h"
#include <cuda.h>
#include <cuda_runtime_api.h>
namespace ffi=xla::ffi;
using B=ffi::Buffer<ffi::F32>;
static CUfunction fn;
extern "C" int init_kernel(const char *path) {
    CUmodule mod;
    if (cuModuleLoad(&mod,path)!=CUDA_SUCCESS) return 1;
    return cuModuleGetFunction(&fn,mod,"kernel");
}
static ffi::Error apply(cudaStream_t stream,B maps,B force,B loads,B offsets,B limits,ffi::Result<B> out) {
    if(!fn || maps.element_count()!=48*6*3 || force.element_count()!=4096*48*3 ||
       loads.element_count()!=48 || offsets.element_count()!=48*6 || limits.element_count()!=48*6 || out->element_count()!=4096*48*3) return ffi::Error::InvalidArgument("wrong motor layout");
    float *a=maps.typed_data(), *b=force.typed_data(), *c=out->typed_data();
    float *l=loads.typed_data(), *o=offsets.typed_data(), *m=limits.typed_data();
    void *args[]={&a,&b,&l,&o,&m,&c};
    if(cuLaunchKernel(fn,3072,1,1,128,1,1,0,(CUstream)stream,args,nullptr)!=CUDA_SUCCESS)
        return ffi::Error::Internal("motor launch failed");
    return ffi::Error::Success();
}
XLA_FFI_DEFINE_HANDLER_SYMBOL(elesim_motor,apply,
    ffi::Ffi::Bind().Ctx<ffi::PlatformStream<cudaStream_t>>().Arg<B>().Arg<B>().Arg<B>().Arg<B>().Arg<B>().Ret<B>(),
    {ffi::Traits::kCmdBufferCompatible});
