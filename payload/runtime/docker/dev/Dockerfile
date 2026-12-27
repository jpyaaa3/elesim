# syntax=docker/dockerfile:1
FROM docker:27.5.1-cli AS docker_cli

FROM ros:humble-ros-base-jammy

COPY --from=docker_cli /usr/local/bin/docker /usr/local/bin/docker
COPY --from=docker_cli /usr/local/libexec/docker/cli-plugins/docker-compose \
    /usr/local/libexec/docker/cli-plugins/docker-compose

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONNOUSERSITE=1 \
    PATH=/opt/openrobots/bin:$PATH \
    PKG_CONFIG_PATH=/opt/openrobots/lib/pkgconfig \
    LD_LIBRARY_PATH=/opt/acados/lib:/opt/openrobots/lib \
    ACADOS_SOURCE_DIR=/opt/acados \
    PYTHONPATH=/opt/openrobots/lib/python3.10/site-packages \
    CMAKE_PREFIX_PATH=/opt/openrobots

RUN --mount=type=cache,id=elesim-dev-apt,target=/var/cache/apt,sharing=locked \
    rm -f /etc/apt/apt.conf.d/docker-clean && \
    printf '%s\n' 'Acquire::Retries "3";' 'Acquire::http::Timeout "30";' 'Acquire::https::Timeout "30";' > /etc/apt/apt.conf.d/80elesim && \
    sed -i -E 's@http://(archive|security)\.ubuntu\.com/@https://\1.ubuntu.com/@g' /etc/apt/sources.list && \
    apt-get update && apt-get install -y --no-install-recommends \
    bash build-essential cmake curl gdb git iputils-ping lsb-release \
    mesa-utils nodejs patch sudo udev usbutils util-linux vim \
    python3-argcomplete python3-colcon-common-extensions python3-dev python3-pip \
    python3-rosdep python3-tk python3-vcstool python3-venv \
    ros-humble-rmw-cyclonedds-cpp ros-humble-rosidl-default-generators \
    ros-humble-sros2 \
    libdbus-1-3 libegl1 libfontconfig1 libfreetype6 libgl1 libglfw3 \
    libglvnd0 libglu1-mesa libglx-mesa0 libice6 libosmesa6 libsm6 \
    libusb-1.0-0 libx11-6 libx11-xcb1 libxcb-icccm4 libxcb-image0 \
    libxcb-keysyms1 libxcb-randr0 libxcb-render-util0 libxcb-render0 \
    libxcb-shape0 libxcb-shm0 libxcb-sync1 libxcb-xfixes0 \
    libxcb-xinerama0 libxcb-xinput0 libxcb-xkb1 libxcb1 libxcursor1 \
    libxext6 libxft2 libxi6 libxinerama1 libxkbcommon-x11-0 \
    libxkbcommon0 libxrandr2 libxrender1 \
    swig libpcl-dev libnlopt-cxx-dev liblemon-dev \
    && rm -rf /var/lib/apt/lists/*

COPY robotpkg.asc /etc/apt/keyrings/robotpkg.asc
RUN --mount=type=cache,id=elesim-dev-apt,target=/var/cache/apt,sharing=locked \
    test "$(dpkg --print-architecture)" = amd64 && \
    echo "deb [arch=amd64 signed-by=/etc/apt/keyrings/robotpkg.asc] http://robotpkg.openrobots.org/packages/debian/pub jammy robotpkg" \
      > /etc/apt/sources.list.d/robotpkg.list && \
    apt-get update && \
    apt-get install -y --no-install-recommends robotpkg-py310-pinocchio && \
    rm -rf /var/lib/apt/lists/*

ARG CASADI_GIT_REF=3.7.2
ARG CASADI_GIT_COMMIT=f959d3175a444d763e4eda4aece48f4c5f4a6f90
ARG OSQP_GIT_REF=v0.6.3
ARG CASADI_BUILD_JOBS=4

# Robotpkg's CasADi is the copy selected by /opt/openrobots on this image.
# Rebuild that exact release with CasADi's native OSQP interface enabled and
# verify the plugin before the development environment is considered usable.
RUN git clone --depth 1 --branch "$CASADI_GIT_REF" \
      https://github.com/casadi/casadi.git /tmp/casadi && \
    test "$(git -C /tmp/casadi rev-parse HEAD)" = "$CASADI_GIT_COMMIT" && \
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
      -DWITH_DOC=OFF && \
    cmake --build /tmp/casadi-build --parallel "$CASADI_BUILD_JOBS" && \
    cmake --install /tmp/casadi-build && \
    ldconfig && \
    python3 -c 'import casadi as ca; assert ca.__version__ == "3.7.2", ca.__version__; assert ca.has_conic("osqp"), ca.CasadiMeta_plugins()' && \
    rm -rf /tmp/casadi /tmp/casadi-build

# Image dependencies only distinguish CPU-only Torch from CUDA-capable Torch.
# Runtime inherit/specific device selection is applied by Compose.
ARG COMPUTE_MODE=cuda
ARG INSTALL_GO2_MPC=1
ARG INSTALL_GO2_PYMPC=0
COPY requirements.lock /tmp/requirements.lock
COPY runtime-contract/ /opt/elesim/runtime-contract/
RUN --mount=type=cache,target=/root/.cache/pip,sharing=locked python3 -m pip install --upgrade "pip<26" "setuptools>=68,<80" wheel && \
    python3 -m pip install "numpy==1.26.4" && \
    if [ "$COMPUTE_MODE" = cpu ]; then \
      python3 -m pip install \
        --index-url https://download.pytorch.org/whl/cpu \
        --extra-index-url https://pypi.org/simple \
        "torch==2.12.1+cpu" "torchvision==0.27.1+cpu"; \
    fi && \
    python3 -m pip install --upgrade-strategy only-if-needed \
      -r /tmp/requirements.lock && \
    if [ "$INSTALL_GO2_MPC" = 1 ]; then \
      python3 -m pip install -c /tmp/requirements.lock \
        "git+https://github.com/elijah-waichong-chan/go2-convex-mpc.git@1c63c6a762779887ab0431fd60db681dede6cb32"; \
    fi && \
    python3 -m pip check && \
    python3 -c 'import importlib.metadata as m; import numpy as np, cv2, torch, pinocchio, genesis; assert np.__version__ == "1.26.4"; assert m.version("genesis-world") == "1.4.5"; assert m.version("quadrants") == "1.3.3"; assert cv2.__version__ == "4.11.0"; torch.from_numpy(np.zeros(1, dtype=np.float32))'

RUN --mount=type=cache,target=/root/.cache/pip,sharing=locked \
    if [ "$COMPUTE_MODE" != cpu ]; then \
      python3 -m pip install -c /tmp/requirements.lock \
        'jax[cuda12]==0.4.38' 'jax-cuda12-plugin==0.4.38' 'jax-cuda12-pjrt==0.4.38'; \
    fi

ARG ELESIM_BUILD_JOBS=2
COPY install_go2_pympc.sh /tmp/elesim/install_go2_pympc.sh
COPY generate_go2_pympc.py /tmp/elesim/generate_go2_pympc.py
RUN --mount=type=cache,target=/root/.cache/pip,sharing=locked \
    if [ "$INSTALL_GO2_PYMPC" = 1 ]; then \
      sh /tmp/elesim/install_go2_pympc.sh \
        /tmp/requirements.lock /tmp/elesim/generate_go2_pympc.py; \
    fi

# aiortc needs a current cryptography release, while Humble's SROS2 CLI uses
# Ubuntu's patched 3.4 ABI.  Keep both: normal applications resolve /usr/local;
# the authority runner prepends /usr/lib/python3/dist-packages for ros2 CLI.
RUN --mount=type=cache,id=elesim-dev-apt,target=/var/cache/apt,sharing=locked \
    apt-get update && apt-get install -y --reinstall --no-install-recommends \
      python3-cffi python3-cryptography && \
    rm -rf /var/lib/apt/lists/*

COPY --from=quadrants_builder /out/ /usr/local/lib/python3.10/dist-packages/quadrants/_lib/core/
COPY engine/ /tmp/elesim/engine/
RUN --mount=type=bind,from=quadrants_builder,source=/out,target=/tmp/qd-built \
    set -eu; \
    site=$(python3 -c 'from importlib.metadata import distribution; print(distribution("quadrants").locate_file(""))'); \
    for name in stationary_joints rigid_substeps frozen_import; do \
      patch --batch --forward --fuzz=0 -d "$site" -p0 < "/tmp/elesim/engine/$name.patch"; \
    done; \
    python3 /tmp/elesim/engine/verify_engine.py "$COMPUTE_MODE" /tmp/qd-built

ARG USERNAME=dev
ARG UID=1000
ARG GID=1000

RUN username="${USERNAME}"; \
    case "${username}" in \
      [a-z_][a-z0-9_-]*) ;; \
      *) username=dev ;; \
    esac; \
    if getent group "${GID}" >/dev/null; then \
      group_name="$(getent group "${GID}" | cut -d: -f1)"; \
    else \
      group_name="${username}"; \
      if getent group "${group_name}" >/dev/null; then \
        group_name="elesim-g${GID}"; \
      fi; \
      groupadd -g "${GID}" "${group_name}"; \
    fi && \
    if getent passwd "${UID}" >/dev/null; then \
      user_name="$(getent passwd "${UID}" | cut -d: -f1)"; \
    else \
      user_name="${username}"; \
      if getent passwd "${user_name}" >/dev/null; then \
        user_name="elesim-u${UID}"; \
      fi; \
      useradd -m -s /bin/bash -u "${UID}" -g "${group_name}" "${user_name}"; \
    fi && \
    echo "${user_name} ALL=(ALL) NOPASSWD:ALL" >> /etc/sudoers

COPY --chmod=0755 dev-env.sh /usr/local/bin/elesim-dev-env
COPY --chmod=0755 entrypoint.sh /usr/local/bin/elesim-dev-entrypoint
# NVIDIA driver libraries can be mounted without their EGL vendor manifest.
# Keep development camera rendering on the same hardware path as Sim images.
RUN mkdir -p /usr/share/glvnd/egl_vendor.d && \
    printf '%s\n' '{"file_format_version":"1.0.0","ICD":{"library_path":"libEGL_nvidia.so.0"}}' \
      > /usr/share/glvnd/egl_vendor.d/10_nvidia.json

USER ${UID}:${GID}
ENTRYPOINT ["/usr/local/bin/elesim-dev-entrypoint"]
CMD ["sleep", "infinity"]
