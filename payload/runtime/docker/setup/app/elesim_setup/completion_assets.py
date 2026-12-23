"""Pinned external completion assets, materialized into immutable Pilot data."""
from pathlib import Path
import hashlib
import http.client
import socket
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
import os
import shutil
import tempfile
from urllib.request import urlopen

ASSETS = {
 'pointr-source.tar.gz': ('https://codeload.github.com/yuxumin/PoinTr/tar.gz/4603257ed3db9e7dad349b712e1b2fe0da207015', 'ab52d68e84bf79e7d7969a826c93672c2ff4d997b714a571b722bcd5f4be668e'),
 'ap_ps55.pth': ('https://huggingface.co/robotic-vt-grasp-project/SGA-GSN/resolve/133836b26c3af5806e2594882c2d445f0e0bda24/checkpoints/shape_completion/ap_ps55.pth', '66e22112aa43e74cd0716012201ea40bda0492e8163897e6e45102e86cb781b7'),
}
MAX_BYTES = 256*1024*1024


def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()


def _transient(error):
    if isinstance(error, HTTPError):
        return error.code in (408, 429, 500, 502, 503, 504)
    reason = error.reason if isinstance(error, URLError) else error
    if isinstance(reason, socket.gaierror):
        return reason.errno == socket.EAI_AGAIN
    return isinstance(reason, (TimeoutError, ConnectionError, http.client.IncompleteRead))


def _save_verified(response, name, expected, cached):
    with tempfile.NamedTemporaryFile(dir=cached.parent, delete=False) as output:
        temporary = Path(output.name)
        try:
            total = 0
            while chunk := response.read(1024 * 1024):
                total += len(chunk)
                if total > MAX_BYTES:
                    raise ValueError(f"Completion asset exceeds size limit: {name}")
                output.write(chunk)
            remaining = getattr(response, "length", None)
            if remaining:
                raise http.client.IncompleteRead(b"", remaining)
            output.flush()
            if digest(temporary) != expected:
                raise ValueError(f"Completion asset checksum mismatch: {name}")
            os.replace(temporary, cached)
        finally:
            temporary.unlink(missing_ok=True)


def _download(name, url, expected, cached, opener, log):
    # Always restart at the pinned URL, since redirects can be short-lived.
    for attempt, delay in enumerate((2, 4, 8, 0), start=1):
        host = urlsplit(url).hostname
        try:
            with opener(url, timeout=60) as response:
                host = urlsplit(getattr(response, "url", url)).hostname
                _save_verified(response, name, expected, cached)
                return
        except (URLError, socket.gaierror, TimeoutError, ConnectionError, http.client.HTTPException) as exc:
            if isinstance(exc, HTTPError):
                host = urlsplit(exc.geturl() or url).hostname
                exc.close()
            reason = f"HTTP {exc.code}" if isinstance(exc, HTTPError) else str(exc)
            detail = f"{name} ({host}, attempt {attempt}/4): {reason}"
            if not delay or not _transient(exc):
                raise RuntimeError(f"Model download failed: {detail}") from exc
            message = f"[models] {detail}. Retrying in {delay}s"
            print(message, flush=True)
            if log is not None and log is not print:
                log(message)
            time.sleep(delay)


def supply(destination, *, cache=None, opener=urlopen, log=None):
    destination=Path(destination)
    cache=Path(cache or os.environ.get('ELESIM_COMPLETION_ASSET_CACHE',
        str(Path(os.environ.get('XDG_CACHE_HOME',Path.home()/'.cache'))/'elesim/model-assets')))
    cache.mkdir(parents=True,exist_ok=True);destination.mkdir(parents=True,exist_ok=True)
    for name,(url,expected) in ASSETS.items():
        target=destination/name
        if target.is_file() and digest(target)==expected:continue
        cached=cache/(expected+'-'+name)
        if not cached.is_file() or digest(cached)!=expected:
            print(f"[models] downloading verified completion asset: {name}", flush=True)
            try:
                _download(name, url, expected, cached, opener, log)
            except (RuntimeError, ValueError, OSError) as exc:
                detail = (f"host={socket.gethostname()} role=pilot stage=model-download "
                          f"{exc} | retries stopped. Check DNS, endpoint, disk and pinned digest, "
                          "then rerun installation to reuse verified assets.")
                try:
                    with tempfile.NamedTemporaryFile(mode="w", dir=cache.parent, prefix="elesim-model-failed-",
                                                     suffix=".log", delete=False) as transcript:
                        transcript.write(detail + "\n")
                    detail += f" log={transcript.name}"
                except OSError:
                    detail += " log=unavailable (check model cache permissions)"
                print(detail, flush=True)
                if log is not None and log is not print:
                    log(detail)
                raise
        with tempfile.NamedTemporaryFile(dir=destination,delete=False) as f:temporary=Path(f.name)
        try:
            shutil.copyfile(cached,temporary)
            if digest(temporary)!=expected:raise ValueError('Completion asset copy failed verification')
            temporary.chmod(0o644);os.replace(temporary,target)
        finally:temporary.unlink(missing_ok=True)
