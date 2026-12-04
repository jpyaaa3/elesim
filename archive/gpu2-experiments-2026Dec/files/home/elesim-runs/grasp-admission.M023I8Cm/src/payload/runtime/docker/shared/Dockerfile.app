# syntax=docker/dockerfile:1
ARG BASE_IMAGE=ros:humble-ros-base-jammy
ARG ROLE
FROM ${BASE_IMAGE} AS see_builder
ENV DEBIAN_FRONTEND=noninteractive
ARG ROLE
RUN --mount=type=cache,target=/var/cache/apt,sharing=locked mkdir -p /opt/elesim/native && \
    if [ "$ROLE" = pilot ]; then \
      rm -f /etc/apt/apt.conf.d/docker-clean && \
      sed -i 's|http://archive.ubuntu.com/|https://archive.ubuntu.com/|g;s|http://security.ubuntu.com/|https://security.ubuntu.com/|g' /etc/apt/sources.list && \
      apt-get -o Acquire::Retries=3 -o Acquire::http::Timeout=30 -o Acquire::https::Timeout=30 update && \
      apt-get -o Acquire::Retries=3 -o Acquire::http::Timeout=30 -o Acquire::https::Timeout=30 install -y --no-install-recommends \
        build-essential cmake libpcl-dev libnlopt-cxx-dev liblemon-dev && \
      rm -rf /var/lib/apt/lists/*; \
    fi
COPY app/ /tmp/see-app/
RUN if [ "$ROLE" = pilot ]; then \
      cmake -S /tmp/see-app/elesim_pilot/vision/see_native -B /tmp/see-build \
        -DCMAKE_BUILD_TYPE=Release && \
      cmake --build /tmp/see-build -j2 && \
      cp /tmp/see-build/libelesim_see.so /opt/elesim/native/; \
    fi

FROM elesim/pilot:merry-badger AS pilot_base
FROM elesim/sim:merry-camel AS sim_base
FROM ${ROLE}_base
ARG ROLE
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
      python -c 'import ctypes; ctypes.CDLL("/opt/elesim/native/libelesim_see.so")'; \
    fi

COPY entrypoint /usr/local/bin/elesim-entrypoint
RUN chmod 0755 /usr/local/bin/elesim-entrypoint
# Open3D's CPU meshing wheel links EGL/USB even without opening a device.
RUN if [ "$ROLE" = pilot ]; then \
      python -c 'import open3d; print("Open3D meshing import:", open3d.__version__)'; \
    fi
WORKDIR /opt/elesim
ENTRYPOINT ["/usr/local/bin/elesim-entrypoint"]
