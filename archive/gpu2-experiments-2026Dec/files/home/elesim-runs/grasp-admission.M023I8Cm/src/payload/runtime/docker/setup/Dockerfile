FROM elesim/tools:merry-ram
COPY interfaces/elesim_interfaces/ /tmp/elesim/ros_ws/src/elesim_interfaces/
RUN . /opt/ros/humble/setup.sh && \
    colcon --log-base /tmp/elesim/ros_ws/log build \
      --base-paths /tmp/elesim/ros_ws/src/elesim_interfaces \
      --build-base /tmp/elesim/ros_ws/build \
      --install-base /opt/elesim/ros/install && \
    test -f /opt/elesim/ros/install/local_setup.bash && \
    rm -rf /tmp/elesim/ros_ws/build /tmp/elesim/ros_ws/log

COPY protocol/ /tmp/elesim/protocol/
COPY app/ /tmp/elesim/app/
RUN --mount=type=cache,target=/root/.cache/pip,sharing=locked python -m pip install --no-deps /tmp/elesim/protocol /tmp/elesim/app && \
    python -m pip check && \
    rm -rf /tmp/elesim

COPY tools-entrypoint /usr/local/bin/elesim-tools-entrypoint
RUN chmod 0755 /usr/local/bin/elesim-tools-entrypoint
ENTRYPOINT ["/usr/local/bin/elesim-tools-entrypoint"]
