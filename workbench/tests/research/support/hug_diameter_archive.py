"""Verify the December 15 development inputs independently of live model admission."""
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import pytest


ROOT = Path(__file__).resolve().parents[4]
ARCHIVE = ROOT / "workbench/evidence/generated/hug-diameter-20261215"
INDEX = "2cf6339514c42e9d557f8623869d4491da922649952b1d882ba5b84e0887abb9"


def verify_inputs(*names):
    data = (ARCHIVE / "checksums.sha256").read_bytes()
    if sha256(data).hexdigest() != INDEX:
        raise ValueError("Changed diameter research index")
    expected = {}
    for line in data.decode().splitlines():
        digest, name = line.split("  ", 1)
        expected[ROOT / name] = digest
    for name in names:
        path = ARCHIVE / name
        if sha256(path.read_bytes()).hexdigest() != expected[path]:
            raise ValueError(f"Changed diameter research input {name}")


# Producer identities recorded in the indexed D200 study and reverse plans.
# These are fixture inputs only. Never use them for training or live admission.
MODEL = "91e032d075fc05edb71c72bfb940997d60aa5abd7d0d2ad76e59b4ba0901b0d5"
PIPELINE = "45a2f3d7f12b30055faccdcd4b4fe6e4180b709ef898b9a437b30384a9d6f178"
REVERSE = "23850bd99e8c3e416b22d0decade05639c51127543e5f5b0283450111a150dc4"


@contextmanager
def d200_replay(*, screen=False):
    """Exercise current command calculations against the authenticated old inputs."""
    from workbench.research.experiments.hug_c import configure
    from workbench.research.experiments.hug_pipeline import contracts, learning
    from workbench.research.experiments.hug_diameter import reselect

    # The experiment readers verify consumed stage files against these manifests.
    verify_inputs("results/tight200/plan.json", "results/tight200/selection.json",
                  "results/tight200/manifest.json")
    if screen:
        verify_inputs("results/catalog200/plan.json", "results/catalog200/manifest.json",
                      "results/probe200/probe.json")
    root = ARCHIVE / "results/tight200"
    if configure.asset_digest() != MODEL or contracts.digest() != PIPELINE:
        with pytest.raises(ValueError, match="Study source/model/mapper mismatch"):
            contracts.load_study(root)
    else:
        contracts.load_study(root)

    # Supply only the historical producer identities. File hashes, candidate
    # generation, reference trajectories and replay checks use the real readers.
    with (patch.object(configure, "asset_digest", return_value=MODEL),
          patch.object(contracts, "digest", return_value=PIPELINE),
          patch.object(learning, "digest", return_value=PIPELINE),
          patch.object(reselect, "ga_digest", return_value=REVERSE)):
        yield
