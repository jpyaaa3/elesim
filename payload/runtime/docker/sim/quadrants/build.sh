#!/bin/bash
# Build only the extension. The Sim image supplies the matching upstream wheel.
set -euo pipefail
export DEBIAN_FRONTEND=noninteractive
apt-get -o Acquire::Retries=3 update
apt-get -o Acquire::Retries=3 install -y --no-install-recommends build-essential ca-certificates curl git ninja-build python3-dev python3-pip unzip zlib1g-dev libzstd-dev
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
cd "$work"
git clone -q --depth 1 --branch v1.3.3 https://github.com/Genesis-Embodied-AI/quadrants.git qd
test "$(git -C qd rev-parse HEAD)" = 00423caa93b620f6f3ebbb5d3f26e74cf56ecf5b
git -C qd submodule update --init --recursive --depth 1 --jobs 4
git -C qd apply /build-input/newton-args.patch
git -C qd apply /build-input/whole-kernel-cse.patch
git -C qd apply /build-input/scene-compile.patch
sdk=taichi-llvm-22.1.0-linux-x86_64
digest=cf5281b874adb06c078990160c93ce125b6091f4deed4b76baa29d6a665bfad5
archive=/var/cache/elesim-sdk/$digest.zip
url="https://github.com/Genesis-Embodied-AI/quadrants-sdk-builds/releases/download/llvm-22.1.0-202603120808/$sdk.zip"
verify_sdk() { printf '%s  %s\n' "$digest" "$1" | sha256sum -c -; }
fetch_sdk() {
    curl -fsSL --retry 3 --connect-timeout 30 --speed-limit 1024 --speed-time 90 \
        "$@" -o "$archive.part" "$url"
}
if [[ ! -f $archive ]] || ! verify_sdk "$archive"; then
    if [[ -s $archive.part ]]; then
        echo "Resuming Quadrants SDK download"
        if ! verify_sdk "$archive.part" 2>/dev/null; then
            fetch_sdk -C - || {
                rc=$?
                if [[ $rc != 33 ]]; then exit "$rc"; fi
                fetch_sdk
            }
        fi
    else
        fetch_sdk
    fi
    if ! verify_sdk "$archive.part"; then
        rm -f "$archive.part"
        exit 1
    fi
    mv "$archive.part" "$archive"
fi
unzip -q "$archive"
export LLVM_DIR="$work/$sdk"
chmod +x "$LLVM_DIR"/bin/*
export PATH="$LLVM_DIR/bin:$PATH"
python3 -m pip install --no-cache-dir --target "$work/tools" cmake==3.31.10 nanobind==2.13.0 numpy==2.2.6
export PYTHONPATH="$work/tools"
"$work/tools/cmake/data/bin/cmake" -S qd -B build -G Ninja -DSKBUILD_PROJECT_VERSION=1.3.3 \
    -DPython_EXECUTABLE=/usr/bin/python3 -DPython3_EXECUTABLE=/usr/bin/python3 \
    -DCMAKE_BUILD_TYPE=Release -DQD_WITH_CUDA=ON -DQD_WITH_AMDGPU=ON -DQD_WITH_VULKAN=ON \
    -DQD_BUILD_TESTS=OFF -DCMAKE_CXX_COMPILER="$LLVM_DIR/bin/clang++" -DCMAKE_C_COMPILER="$LLVM_DIR/bin/clang"
ninja -C build -j"${ELESIM_QUADRANTS_JOBS:-2}" quadrants_python
extension="quadrants_python$(python3-config --extension-suffix)"
mapfile -t binaries < <(find build -type f -name "$extension")
test "${#binaries[@]}" = 1
install -m 755 -s "${binaries[0]}" "/out/$extension"
