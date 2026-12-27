# syntax=docker/dockerfile:1
ARG BASE_IMAGE=ros:humble-ros-base-jammy
FROM ${BASE_IMAGE} AS see_builder
ENV DEBIAN_FRONTEND=noninteractive
ARG ROLE
RUN --mount=type=cache,target=/var/cache/apt,sharing=locked mkdir -p /opt/elesim/native && \
    if [ "$ROLE" = pilot ]; then \
      rm -f /etc/apt/apt.conf.d/docker-clean && \
      sed -i -E 's@http://(archive|security|ports)\.ubuntu\.com/@https://\1.ubuntu.com/@g' /etc/apt/sources.list && \
      apt-get -o Acquire::Retries=3 -o Acquire::http::Timeout=30 -o Acquire::https::Timeout=30 update && \
      apt-get -o Acquire::Retries=3 -o Acquire::http::Timeout=30 -o Acquire::https::Timeout=30 install -y --no-install-recommends \
        build-essential cmake libpcl-dev libnlopt-cxx-dev liblemon-dev && \
      rm -rf /var/lib/apt/lists/*; \
    fi
COPY see-native/ /tmp/see-native/
ARG ELESIM_BUILD_JOBS=2
RUN if [ "$ROLE" = pilot ]; then \
      cmake -S /tmp/see-native -B /tmp/see-build \
        -DCMAKE_BUILD_TYPE=Release && \
      cmake --build /tmp/see-build -j"$ELESIM_BUILD_JOBS" && \
      cp /tmp/see-build/libelesim_see.so /opt/elesim/native/; \
    fi

RUN --mount=type=bind,source=app,target=/tmp/role-app \
    if [ "$ROLE" = pilot ]; then \
      c++ -std=c++17 -O3 -shared -fPIC /tmp/role-app/elesim_pilot/robot/arm/manual_sweep.cpp \
        -o /opt/elesim/native/libelesim_manual.so; \
    fi

FROM ${BASE_IMAGE}

ARG ROLE
ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HOME=/var/lib/elesim \
    PATH=/opt/openrobots/bin:$PATH \
    PKG_CONFIG_PATH=/opt/openrobots/lib/pkgconfig \
    LD_LIBRARY_PATH=/opt/elesim/cuda-compat/lib:/opt/acados/lib:/opt/openrobots/lib \
    ACADOS_SOURCE_DIR=/opt/acados \
    PYTHONPATH=/opt/openrobots/lib/python3.10/site-packages \
    CMAKE_PREFIX_PATH=/opt/openrobots

RUN set -eux; \
    packages="ca-certificates python3-colcon-common-extensions python3-pip python3-venv python-is-python3 ros-humble-rmw-cyclonedds-cpp ros-humble-rosidl-default-generators ros-humble-sros2"; \
    case "$ROLE" in \
      pilot) packages="$packages libpcl-common1.12 libpcl-octree1.12 libnlopt0 liblemon1.3.1 nodejs libgl1 libglib2.0-0 libgomp1 curl xz-utils git build-essential python3-dev" ;; \
      ui) packages="$packages libgl1 libgl1-mesa-dri libglx-mesa0 libglu1-mesa libglfw3 libx11-6 libxcursor1 libxi6 libxinerama1 libxrandr2 libxxf86vm1 libfontconfig1" ;; \
      sim) packages="$packages build-essential cmake curl git python3-dev swig python3-pip python-is-python3 libgl1 libgl1-mesa-dri libegl1 libegl-mesa0 libglx-mesa0 libosmesa6 libglfw3 libglib2.0-0 libx11-6 libxext6 libxrender1" ;; \
      *) echo "unsupported role: $ROLE" >&2; exit 2 ;; \
    esac; \
    sed -i -E 's@https?://(archive|security)\.ubuntu\.com/ubuntu@https://archive.ubuntu.com/ubuntu@g' /etc/apt/sources.list; \
    apt-get update; \
    apt-get install -y --no-install-recommends $packages; \
    rm -rf /var/lib/apt/lists/*; \
    mkdir -p "$HOME" /opt/elesim

# Pinocchio's pip dependency graph is not compatible with the NumPy 1.x ABI
# used by this project.  Sim images use the same Robotpkg build as the
# validated development image instead.
COPY robotpkg.asc /etc/apt/keyrings/robotpkg.asc
RUN set -eu; if [ "$ROLE" = sim ]; then \
      test "$(dpkg --print-architecture)" = amd64 || { \
        echo "sim container currently supports amd64 only" >&2; exit 2; \
      }; \
      echo "deb [arch=amd64 signed-by=/etc/apt/keyrings/robotpkg.asc] http://robotpkg.openrobots.org/packages/debian/pub jammy robotpkg" \
        > /etc/apt/sources.list.d/robotpkg.list; \
      apt-get update; \
      apt-get install -y --no-install-recommends robotpkg-py310-pinocchio; \
      rm -rf /var/lib/apt/lists/*; \
    fi

ARG CASADI_GIT_REF=3.7.2
ARG CASADI_GIT_COMMIT=f959d3175a444d763e4eda4aece48f4c5f4a6f90
ARG OSQP_GIT_REF=v0.6.3
ARG CASADI_BUILD_JOBS=4

# Robotpkg supplies the CasADi core used by Pinocchio, and its default build
# does not include CasADi's native OSQP conic interface.  Build the pinned
# CasADi release in that same prefix so the runtime's /opt/openrobots
# PYTHONPATH/LD_LIBRARY_PATH cannot silently select the plugin-less copy.
RUN set -eu; if [ "$ROLE" = sim ]; then \
      git clone --depth 1 --branch "$CASADI_GIT_REF" \
        https://github.com/casadi/casadi.git /tmp/casadi; \
      test "$(git -C /tmp/casadi rev-parse HEAD)" = "$CASADI_GIT_COMMIT"; \
      cmake -S /tmp/casadi -B /tmp/casadi-build \
        -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_INSTALL_PREFIX=/opt/openrobots \
        -DPYTHON_PREFIX=/opt/openrobots/lib/python3.10/site-packages \
        -DWITH_PYTHON=ON \
        -DWITH_PYTHON3=ON \
        -DWITH_OSQP=ON \
        -DWITH_BUILD_OSQP=ON \
        -DBUILD_OSQP_VERSION="$OSQP_GIT_REF" \
        -DWITH_EXAMPLES=OFF \
        -DWITH_DOC=OFF; \
      cmake --build /tmp/casadi-build --parallel "$CASADI_BUILD_JOBS"; \
      cmake --install /tmp/casadi-build; \
      ldconfig; \
      python -c 'import casadi as ca; assert ca.__version__ == "3.7.2", ca.__version__; assert ca.has_conic("osqp"), ca.CasadiMeta_plugins()'; \
      rm -rf /tmp/casadi /tmp/casadi-build; \
    fi

# Image dependencies only distinguish CPU-only Torch from CUDA-capable Torch.
# Runtime inherit/specific device selection is applied by Compose below.
ARG COMPUTE_MODE=cuda
ARG PILOT_TORCH_STACK=generic
ARG TARGETARCH
COPY install_jetson_cuda.sh /tmp/elesim/install_jetson_cuda.sh
RUN --mount=type=cache,target=/var/cache/apt,sharing=locked set -eu; \
    case "$PILOT_TORCH_STACK" in \
      generic) ;; \
      jetson-cu126) \
        test "$ROLE" = pilot; test "$TARGETARCH" = arm64; test "$COMPUTE_MODE" = cuda; \
        sh /tmp/elesim/install_jetson_cuda.sh ;; \
      *) echo "unsupported Pilot Torch stack: $PILOT_TORCH_STACK" >&2; exit 2 ;; \
    esac
RUN --mount=type=cache,target=/var/lib/elesim/.cache/pip,sharing=locked python -m pip install --upgrade "pip<26" "setuptools>=68,<80" wheel && \
    if { [ "$ROLE" = pilot ] || [ "$ROLE" = sim ]; } && [ "$PILOT_TORCH_STACK" = generic ]; then \
      if [ "$COMPUTE_MODE" = cpu ]; then \
        torch_index="https://download.pytorch.org/whl/cpu"; \
        torch_version="2.12.1+cpu"; \
      else \
        torch_index="https://pypi.org/simple"; \
        torch_version="2.12.1"; \
      fi; \
      if [ "$ROLE" = pilot ]; then \
        python -m pip install --index-url "$torch_index" \
          "torch==$torch_version" "torchvision==0.27.1"; \
      else \
        python -m pip install --index-url "$torch_index" \
          "torch==$torch_version"; \
      fi; \
    fi

COPY requirements.lock /opt/elesim/requirements.lock
RUN --mount=type=cache,target=/var/lib/elesim/.cache/pip,sharing=locked python -m pip install -r /opt/elesim/requirements.lock

# cuRobo imports Torch during metadata generation. Cache the Jetson toolchain
# and install Torch's shared libraries before running any cuRobo build hooks.
RUN --mount=type=cache,target=/var/cache/apt,sharing=locked \
    if [ "$PILOT_TORCH_STACK" = jetson-cu126 ]; then \
      apt-get -o Acquire::Retries=5 update && \
      apt-get -o Acquire::Retries=5 install -y --no-install-recommends \
        cuda-nvcc-12-6=12.6.68-1 cuda-libraries-dev-12-6=12.6.11-1 libnuma1 libatomic1 && \
      rm -rf /var/lib/apt/lists/*; \
    fi

# Published wheels must be reusable across hosts and GPU replacements.
ARG ELESIM_CUROBO_JOBS=1
ARG ELESIM_NVCC_THREADS=1
# Previous managers generate see-native for every role. They have no wheel
# digest and always take the source path, even with this newer recipe.
ARG ELESIM_CUROBO_INPUT=see-native
ARG ELESIM_CUROBO_SHA256
COPY install_curobo.sh patch_curobo.py /tmp/elesim/
RUN --mount=type=cache,target=/var/cache/apt,sharing=locked \
    --mount=type=bind,source=${ELESIM_CUROBO_INPUT},target=/mnt/elesim-native \
    --mount=type=cache,target=/var/lib/elesim/.cache/pip,sharing=locked \
    if [ "$PILOT_TORCH_STACK" = jetson-cu126 ]; then \
      python -c 'import torch' && /bin/sh /tmp/elesim/install_curobo.sh; \
    elif [ "$ROLE:$TARGETARCH:$COMPUTE_MODE" = pilot:amd64:cuda ]; then \
      curl -fsSL https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2204/x86_64/cuda-keyring_1.1-1_all.deb -o /tmp/cuda-keyring.deb && \
      echo 'd93190d50b98ad4699ff40f4f7af50f16a76dac3bb8da1eaaf366d47898ff8df  /tmp/cuda-keyring.deb' | sha256sum -c - && \
      dpkg -i /tmp/cuda-keyring.deb && apt-get update && \
      apt-get install -y --no-install-recommends cuda-nvcc-13-0 cuda-cudart-dev-13-0 cuda-cccl-13-0 && \
      CUDA_HOME=/usr/local/cuda-13.0 TORCH_CUDA_ARCH_LIST='7.5;8.0;8.6;8.9;9.0;12.0+PTX' sh /tmp/elesim/install_curobo.sh && \
      rm -rf /var/lib/apt/lists/*; \
    fi

# Jetson's Torch wheel omits Triton. Keep the ARM64 wheel separate from the
# Torch/cuRobo layers so updating the AdaPoinTr runtime does not rebuild them.
RUN --mount=type=cache,target=/var/lib/elesim/.cache/pip,sharing=locked \
    if [ "$PILOT_TORCH_STACK" = jetson-cu126 ]; then \
      python -m pip install --no-deps --retries 5 --timeout 60 \
        'triton @ https://files.pythonhosted.org/packages/44/ba/b1b04f4b291a3205d95ebd24465de0e5bf010a2df27a4e58a9b5f039d8f2/triton-3.6.0-cp310-cp310-manylinux_2_27_aarch64.manylinux_2_28_aarch64.whl#sha256=6c723cfb12f6842a0ae94ac307dba7e7a44741d720a40cf0e270ed4a4e3be781'; \
    fi

# BuildKit has no GPU. Check the CUDA user-space linkage and CPU extension now;
# an actual Orin CUDA/NMS/YOLO probe remains a separate runtime verification.
RUN if [ "$PILOT_TORCH_STACK" = jetson-cu126 ]; then \
      python -c 'import triton, triton.language; assert triton.__version__ == "3.6.0"' || { echo "role=pilot stage=jetson-dependencies - check pinned ARM64 Triton 3.6.0 and Python 3.10 before rebuilding" >&2; exit 1; }; \
      python -m pip check && \
      python -c 'import numpy as np, torch, torchvision; assert torch.__version__ == "2.11.0"; assert torch.version.cuda == "12.6"; assert torchvision.__version__ == "0.26.0"; assert torch.ops.torchvision._cuda_version() == 12060; torch.from_numpy(np.zeros(1, dtype=np.float32)); assert torchvision.ops.nms(torch.tensor([[0., 0., 1., 1.]]), torch.tensor([1.]), 0.5).tolist() == [0]; assert torchvision.io.encode_jpeg(torch.zeros((3, 8, 8), dtype=torch.uint8)).numel() > 0'; \
    fi

RUN --mount=type=cache,target=/var/lib/elesim/.cache/pip,sharing=locked \
    if [ "$ROLE" = sim ] && [ "$COMPUTE_MODE" != cpu ]; then \
      python -m pip install -c /opt/elesim/requirements.lock \
        'jax[cuda12]==0.4.38' 'jax-cuda12-plugin==0.4.38' 'jax-cuda12-pjrt==0.4.38'; \
    fi

ARG INSTALL_GO2_PYMPC=0
ARG ELESIM_BUILD_JOBS=2
COPY install_go2_pympc.sh /tmp/elesim/install_go2_pympc.sh
COPY generate_go2_pympc.py /tmp/elesim/generate_go2_pympc.py
RUN --mount=type=cache,target=/var/lib/elesim/.cache/pip,sharing=locked \
    if [ "$ROLE" = sim ] && [ "$INSTALL_GO2_PYMPC" = 1 ]; then \
      sh /tmp/elesim/install_go2_pympc.sh \
        /opt/elesim/requirements.lock /tmp/elesim/generate_go2_pympc.py; \
    fi

ARG INSTALL_GO2_MPC=1
RUN --mount=type=cache,target=/var/lib/elesim/.cache/pip,sharing=locked if [ "$ROLE" = sim ] && [ "$INSTALL_GO2_MPC" = 1 ]; then \
      python -m pip install -c /opt/elesim/requirements.lock \
        "git+https://github.com/elijah-waichong-chan/go2-convex-mpc.git@1c63c6a762779887ab0431fd60db681dede6cb32"; \
    fi && \
    if [ "$ROLE" = sim ]; then \
      python -m pip install "setuptools>=68,<80" && \
      python -c 'import importlib.metadata as m; import numpy as np, cv2, torch, pinocchio, genesis; assert np.__version__ == "1.26.4"; assert m.version("genesis-world") == "1.4.5"; assert m.version("quadrants") == "1.3.3"; assert cv2.__version__ == "4.11.0"; torch.from_numpy(np.zeros(1, dtype=np.float32))'; \
    fi

COPY interfaces/elesim_interfaces/ /tmp/elesim/ros_ws/src/elesim_interfaces/
RUN . /opt/ros/humble/setup.sh && \
    colcon --log-base /tmp/elesim/ros_ws/log build \
      --base-paths /tmp/elesim/ros_ws/src/elesim_interfaces \
      --build-base /tmp/elesim/ros_ws/build \
      --install-base /opt/elesim/ros/install && \
    rm -rf /tmp/elesim/ros_ws/build /tmp/elesim/ros_ws/log

COPY protocol/ /tmp/elesim/protocol/
COPY app/ /tmp/elesim/app/
RUN --mount=type=cache,target=/var/lib/elesim/.cache/pip,sharing=locked python -m pip install --no-deps /tmp/elesim/protocol /tmp/elesim/app && \
    python -m pip check && \
    if [ "$PILOT_TORCH_STACK" = jetson-cu126 ]; then \
      python -c 'from elesim_pilot.reconstruction import adapointr_ops; print("AdaPoinTr Triton:", adapointr_ops.triton.__version__)'; \
    fi && \
    rm -rf /tmp/elesim

# The NVIDIA runtime mounts driver libraries but runc's --gpus hook may omit
# the GLVND vendor manifest. Without it EGL silently selects Mesa/llvmpipe.
# GLVND skips an unavailable vendor on CPU-only hosts; no driver is installed.
RUN if [ "$ROLE" = sim ]; then \
      mkdir -p /usr/share/glvnd/egl_vendor.d && \
      printf '%s\n' '{"file_format_version":"1.0.0","ICD":{"library_path":"libEGL_nvidia.so.0"}}' \
        > /usr/share/glvnd/egl_vendor.d/10_nvidia.json; \
    fi

COPY --from=see_builder /opt/elesim/native/ /opt/elesim/native/
RUN if [ "$ROLE" = pilot ]; then \
      python -c 'import ctypes; ctypes.CDLL("/opt/elesim/native/libelesim_see.so"); lib=ctypes.CDLL("/opt/elesim/native/libelesim_manual.so"); lib.manual_sweep_v4'; \
    fi

COPY entrypoint /usr/local/bin/elesim-entrypoint
RUN chmod 0755 /usr/local/bin/elesim-entrypoint
# Open3D's CPU meshing wheel links EGL/USB even without opening a device.
RUN if [ "$ROLE" = pilot ]; then \
      apt-get update && apt-get install -y --no-install-recommends libegl1 libusb-1.0-0 && \
      rm -rf /var/lib/apt/lists/* && \
      python -c 'import open3d; print("Open3D meshing import:", open3d.__version__)'; \
    fi
WORKDIR /opt/elesim
ENTRYPOINT ["/usr/local/bin/elesim-entrypoint"]
