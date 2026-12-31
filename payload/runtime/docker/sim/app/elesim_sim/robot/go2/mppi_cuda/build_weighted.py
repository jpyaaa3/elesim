"""Build the packaged scalar MPPI scorer or force projection with CUDA 12.9 NVRTC and jaxlib 0.4.38.

Run in the development environment with the nvidia wheel directory as argument.
The runtime loads the embedded sm_86 image and only needs the CUDA driver.
"""
import argparse
import ctypes as c
from pathlib import Path
import subprocess
import tempfile


def compile_image(nvidia, source):
    lib = c.CDLL(str(nvidia / "cuda_nvrtc/lib/libnvrtc.so.12"))
    program = c.c_void_p()

    def check(code):
        if code:
            raise RuntimeError(f"NVRTC error {code}")

    check(lib.nvrtcCreateProgram(c.byref(program), source, b"rollout.cu", 0, None, None))
    try:
        flags = [b"--std=c++17", b"--gpu-architecture=sm_86", b"--fmad=false", b"-DELESIM_WEIGHTED_SCORE"]
        status = lib.nvrtcCompileProgram(program, len(flags), (c.c_char_p * len(flags))(*flags))
        size = c.c_size_t()
        if status:
            check(lib.nvrtcGetProgramLogSize(program, c.byref(size)))
            log = c.create_string_buffer(size.value)
            check(lib.nvrtcGetProgramLog(program, log))
            raise RuntimeError(log.value.decode())
        check(lib.nvrtcGetCUBINSize(program, c.byref(size)))
        image = c.create_string_buffer(size.value)
        check(lib.nvrtcGetCUBIN(program, image))
        return image.raw
    finally:
        lib.nvrtcDestroyProgram(c.byref(program))


def main():
    from jax.extend import ffi

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("nvidia", type=Path)
    parser.add_argument("--projection", action="store_true", help="build the 4096-path force projection")
    args = parser.parse_args()
    nvidia = args.nvidia.resolve()
    name = "projection" if args.projection else "weighted"
    source = "projection.cu" if args.projection else "rollout.cu"
    root = Path(__file__).resolve().parent
    image = compile_image(nvidia, (root / source).read_bytes())
    with tempfile.TemporaryDirectory(dir=root) as temp:
        build = Path(temp)
        output = build / f"{name}_sm86.so"
        (build / f"{name}_image.h").write_text(
            f"alignas(16) static const unsigned char {name}_image[] = {{"
            + ",".join(map(str, image)) + "};\n")
        subprocess.run(["g++", "-O3", "-std=c++17", "-fPIC", "-shared", "-pthread",
                        "-I", ffi.include_dir(), "-I", str(build),
                        "-I", str(nvidia / "cuda_runtime/include"),
                        "-I", str(nvidia / "cuda_nvcc/include"),
                        f"{name}.cc", "-l:libcuda.so.1", "-o", str(output)], cwd=root, check=True)
        subprocess.run(["strip", "--strip-unneeded", str(output)], check=True)
        output.replace(root / output.name)


if __name__ == "__main__":
    main()
