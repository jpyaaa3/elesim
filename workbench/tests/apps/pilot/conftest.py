"""Build the operator-only native geometry kernel for host and dev tests."""
from pathlib import Path
import subprocess

import pytest


@pytest.fixture(scope='session')
def manual_library(tmp_path_factory):
    from elesim_pilot.robot.arm import predicted_manual

    library = tmp_path_factory.mktemp('manual')/'manual.so'
    src = Path(predicted_manual.__file__).with_name('manual_sweep.cpp')
    subprocess.run(['c++', '-std=c++17', '-O3', '-shared', '-fPIC', str(src), '-o', str(library)], check=True)
    return library
