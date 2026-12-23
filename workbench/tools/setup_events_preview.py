"""Open both setup pages with preview-only controls and simulated backends."""
import argparse
from contextlib import ExitStack
from pathlib import Path
import secrets
import shutil
import subprocess
import tempfile
from threading import Thread
from unittest.mock import patch
import webbrowser

import connection_manager_preview as manager
import setup_preview as wizard
from elesim_connections import connection_gui
from elesim_setup import gui, network


class HostPreviewHandler(gui.WizardRequestHandler):
    """Switch only the simulated host. Validation uses the same capabilities as the form."""

    def do_POST(self):
        if self.path != "/api/preview-host":
            return super().do_POST()
        if self._authorized():
            self._call(self.switch_host)

    def switch_host(self):
        app = self.server.application
        host = self._body().get("host")
        if host not in ("pc", "jetson"):
            raise ValueError("Unknown preview host")
        if app.job_snapshot()["status"] in ("running", "cancelling"):
            raise ValueError("Wait for the simulated installation to finish.")
        app.capabilities = wizard._preview_capabilities(jetson=host == "jetson")
        return app.context()


def assets(root, destination):
    shutil.copytree(root, destination)
    for ext, name in (("js", "app.js"), ("css", "style.css")):
        extra = Path(__file__).with_name(f"setup_events_preview.{ext}")
        with (destination / name).open("ab") as output:
            output.write(b"\n" + extra.read_bytes())
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-open", action="store_true")
    args = parser.parse_args()
    with ExitStack() as stack:
        root = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix="elesim-events-")))
        for module, name, folder in ((gui, "web_root", "wizard"),
                                     (connection_gui, "connection_manager_web_root", "manager")):
            directory = assets(getattr(module, name)(), root / folder)
            stack.enter_context(patch.object(module, name, return_value=directory))
        hint = network.TailscaleDetection(True, "tailscale0", ("100.101.125.114",))
        for module in (gui, network):
            stack.enter_context(patch.object(module, "detect_tailscale", return_value=hint))
        setup, prefix = wizard._application(secrets.token_urlsafe(24))
        stack.callback(shutil.rmtree, prefix, ignore_errors=True)
        setup.allowed_roots = (prefix,)
        # A mixed install validates a sibling <prefix>-robot alongside the container prefix.
        setup.invocation_dir = prefix / "elesim"
        setup.invocation_dir.mkdir()
        for name in ("bin", "workspace", "demo"):
            (setup.invocation_dir / name).mkdir()
        state = root / "topology.json"
        manager._topology().save(state)
        connections = manager.PreviewApplication(
            state_path=state, token=secrets.token_urlsafe(24), runner=manager._runner,
            status_provider=manager._status, local_install_root=Path("/home/user/ws/newsim"),
            local_bin_dir=Path("/home/user/ws/newsim/bin"), gpu_mode="inherit")
        stack.callback(connections.cancel_and_wait)
        threads = []
        for server_type, app in ((gui.WizardServer, setup),
                                 (connection_gui.ConnectionManagerServer, connections)):
            server = stack.enter_context(server_type(("127.0.0.1", 0), app))
            if app is setup:
                server.RequestHandlerClass = HostPreviewHandler
            thread = Thread(target=server.serve_forever, daemon=True)
            thread.start()
            threads.append(thread)
            stack.callback(server.shutdown)
            url = f"http://127.0.0.1:{server.server_port}/?token={app.token}"
            if args.no_open:
                print(url, flush=True)
            elif shutil.which("powershell.exe"):
                subprocess.run(["powershell.exe", "-NoProfile", "-Command",
                                f"Start-Process '{url}'"], check=True)
            else:
                webbrowser.open_new_tab(url)
        try:
            for thread in threads:
                thread.join()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
