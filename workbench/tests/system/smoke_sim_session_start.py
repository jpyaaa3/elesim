"""Check the first UI session exchange on a fresh, private SROS2 loopback.

Run with python3 -m workbench.tests.system.smoke_sim_session_start.
Only the scene readiness callback and post-grant media negotiation are simulated.
"""

from contextlib import closing
import multiprocessing as mp
import os
from pathlib import Path
import tempfile
import time
import uuid

from elesim_protocol import DdsRuntimeSettings, EndpointDescriptor, PeerClient
from elesim_ui.sim_session import UiSimSession

from .first_motion import _settings


class _Session(UiSimSession):
    def _negotiate_receivers(self, client, opened, *, allow_partial=False):
        return {}


class _UiPeer(PeerClient):
    attempts = 0
    first_open = None

    def send(self, message_type, **kwargs):
        if message_type == "open_simulation_session":
            self.attempts += 1
            if self.first_open is None:
                self.first_open = time.monotonic()
        return super().send(message_type, **kwargs)


def _ui(settings, building, done):
    ui_id = settings.system_id + "-ui"
    sim_id = settings.system_id + "-sim"
    session = _Session(ui_id=ui_id, sim_id=sim_id, settings=settings, autostart=False)
    received_building = False
    with closing(session), closing(_UiPeer(EndpointDescriptor(ui_id, "ui"), settings=settings)) as peer:
        # Start the production UI loop immediately, without discovery barriers or warm-up traffic.
        deadline = time.monotonic() + 25
        while not session.active_sim_id:
            session.run_cycle(peer)
            if "session open timed out" in session.last_error:
                raise TimeoutError(session.last_error)
            received_building |= "scene is still building" in session.last_error
            if time.monotonic() >= deadline:
                raise TimeoutError(f"UI failed to connect: {session.last_error}")
        if session.active_sim_id != sim_id or not session.active_sim_boot_id:
            raise AssertionError("UI did not open the expected Sim session")
        if peer.attempts != 1 + int(building) or received_building != building:
            raise AssertionError(f"unexpected opens={peer.attempts}, received_building={received_building}")
        elapsed_ms = (time.monotonic() - peer.first_open) * 1000
        print(f"UI connected building={building} opens={peer.attempts} "
              f"timeouts=0 first_open_to_grant_ms={elapsed_ms:.2f}", flush=True)
        done.set()


def _sim(settings, building, done):
    received = 0

    def ready():
        nonlocal received
        received += 1
        if building and received == 1:
            return False, "scene is still building"
        return True

    descriptor = EndpointDescriptor(settings.system_id + "-sim", "sim")
    with closing(PeerClient(descriptor, settings=settings, simulation_session_ready_provider=ready)) as peer:
        while not done.is_set():
            peer.heartbeat()
            list(peer.receive(timeout_ms=10))
        if received != 1 + int(building):
            raise AssertionError(f"Sim received {received} opens, building={building}")


def _run(root, building):
    system = "session_" + uuid.uuid4().hex[:10]
    settings = _settings(root, system, sros2=True)
    ctx = mp.get_context("spawn")
    done = ctx.Event()
    children = []
    try:
        for role, worker in (("sim", _sim), ("ui", _ui)):
            config = DdsRuntimeSettings(**settings[role])
            child = ctx.Process(target=worker, name=role, args=(config, building, done))
            child.start()
            children.append(child)
        deadline = time.monotonic() + 40
        while any(child.is_alive() for child in children):
            if time.monotonic() >= deadline or any(child.exitcode for child in children):
                break
            time.sleep(.05)
        failures = {p.name: p.exitcode for p in children if p.exitcode != 0}
        if failures or not done.is_set():
            raise RuntimeError(f"SROS2 session startup failed, building={building}, exits={failures}")
    finally:
        for child in children:
            if child.is_alive():
                child.terminate()
            child.join(timeout=3)
            if child.is_alive():
                child.kill()
                child.join()


if __name__ == "__main__":
    os.environ.pop("ROS_SECURITY_ENCLAVE_OVERRIDE", None)
    for building in (False, True):
        with tempfile.TemporaryDirectory(prefix="elesim-session-") as directory:
            _run(Path(directory), building)
