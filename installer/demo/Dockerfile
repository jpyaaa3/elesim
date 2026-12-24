# Build with a locally owned, role-matched dependency image; no network.
ARG BASE=scratch
FROM ${BASE}
ARG ROLE
USER root
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
COPY wheels/ /opt/elesim/demo-wheels/
COPY config/ /opt/elesim/config/
COPY data/ /opt/elesim/data/
COPY demo-entry /usr/local/bin/elesim-demo
RUN set -eu; chmod 755 /usr/local/bin/elesim-demo; \
    python3 -m pip install --no-index --no-deps --force-reinstall --no-cache-dir /opt/elesim/demo-wheels/*.whl; \
    case "$ROLE" in \
      pilot) command -v node; \
        src=$(python3 -c "import elesim_pilot as m; print(m.__path__[0])"); \
        mkdir -p /opt/elesim/native; \
        g++ -std=c++17 -O3 -shared -fPIC "$src/robot/arm/manual_sweep.cpp" -o /opt/elesim/native/libelesim_manual.so; \
        python3 -c 'import elesim_pilot.demo, ctypes; ctypes.CDLL("/opt/elesim/native/libelesim_manual.so").manual_sweep_v4' ;; \
      sim) python3 -c "import elesim_sim.main, aiortc; from elesim_sim.demo import load_d100; load_d100(); from importlib.metadata import version; assert version('genesis-world') == '1.4.5' and version('quadrants') == '1.3.3'" ;; \
      ui) python3 -c 'import elesim_ui.demo, imgui, glfw, aiortc; from elesim_ui.sim_view import SimView' ;; \
      *) exit 64 ;; \
    esac
WORKDIR /opt/elesim
ENTRYPOINT ["/usr/local/bin/elesim-demo"]
CMD []
