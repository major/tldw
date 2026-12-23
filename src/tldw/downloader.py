"""Run each download in a fresh Linux process group and staging directory."""

import asyncio
import logging
import os
import signal
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from tldw.audio import DownloadResult, ProbeState
from tldw.download_runner import RESULT, DownloadRequest

logger = logging.getLogger(__name__)
_COMMAND = (sys.executable, "-m", "tldw.download_runner")
_GRACE_SECONDS = 3.0


async def _drain(stream: asyncio.StreamReader, limit: int) -> bytes:
    """Keep a bounded prefix but drain to EOF so a noisy child cannot block."""
    data = bytearray()
    while chunk := await stream.read(65536):
        if len(data) < limit:
            data.extend(chunk[:limit - len(data)])
    return bytes(data)


async def _exchange(proc: asyncio.subprocess.Process, request: bytes) -> bytes:
    assert proc.stdin and proc.stdout and proc.stderr
    proc.stdin.write(request)
    proc.stdin.close()
    output, diagnostics, status = await asyncio.gather(
        _drain(proc.stdout, 65536), _drain(proc.stderr, 8192), proc.wait()
    )
    if diagnostics:
        logger.warning("Download runner: %s", diagnostics.decode(errors="replace").strip())
    if status:
        raise RuntimeError(f"Download runner exited with status {status}")
    return output


async def _stop(proc: asyncio.subprocess.Process) -> None:
    # The leader can exit before a descendant that ignores TERM, even when
    # the descendant closed its copies of the pipes. Check the entire group.
    try:
        os.killpg(proc.pid, signal.SIGTERM)
        loop = asyncio.get_running_loop()
        deadline = loop.time() + _GRACE_SECONDS
        while loop.time() < deadline:
            await asyncio.sleep(0.05)
            os.killpg(proc.pid, 0)
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    await proc.wait()


async def download_audio(
    url: str, *, dest_dir: Path, cookies_file: Path | None,
    include_live: bool, timeout_s: float,
) -> DownloadResult:
    dest_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest_dir) as stage:
        request = DownloadRequest(
            url=url, dest_dir=Path(stage), cookies_file=cookies_file, include_live=include_live
        )
        deadline = asyncio.get_running_loop().time() + timeout_s
        spawn = asyncio.create_task(asyncio.create_subprocess_exec(
            *_COMMAND, start_new_session=True, stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
        ))
        try:
            proc = await asyncio.shield(spawn)
        except asyncio.CancelledError:
            await _stop(await spawn)
            raise

        exchange = asyncio.create_task(_exchange(proc, request.model_dump_json().encode()))
        try:
            async with asyncio.timeout_at(deadline):
                output = await asyncio.shield(exchange)
        except (TimeoutError, asyncio.CancelledError) as exc:
            # Keep draining while terminating; wait() can otherwise deadlock
            # when a pipe transport has paused reading at its high water mark.
            cleanup = asyncio.gather(_stop(proc), exchange, return_exceptions=True)
            try:
                await asyncio.shield(cleanup)
            except asyncio.CancelledError:
                # Shutdown may arrive during the timeout's TERM grace period.
                await cleanup
                raise
            if isinstance(exc, asyncio.CancelledError):
                raise
            return DownloadResult(ProbeState.TIMEOUT, None, "download_timeout")

        result = RESULT.validate_json(output)
        if result.state is not ProbeState.READY:
            return result
        raw = Path(result.path or "")
        if raw.parent != Path(stage) or raw.is_symlink() or not raw.is_file() or not raw.stat().st_size:
            raise ValueError("Download runner returned invalid media")
        published = raw.replace(dest_dir / raw.name)
        return DownloadResult(result.state, str(published), result.detail)
