"""Test the download supervisor's import boundary and subprocess lifecycle."""

import asyncio
import os
import subprocess
import sys
from pathlib import Path
from textwrap import dedent

import pytest

from tldw import downloader
from tldw.audio import DownloadResult, ProbeState


def test_downloader_import_does_not_load_child_dependencies() -> None:
    """Import the supervisor in a clean interpreter without loading the child."""
    source = Path(__file__).resolve().parents[1] / "src"
    probe = dedent("""\
        import sys
        import pytest_socket

        pytest_socket.disable_socket()
        sys.path.insert(0, sys.argv[1])

        import tldw.downloader

        forbidden = ("tldw.download_runner", "tldw.audio", "yt_dlp")
        loaded = sorted(
            name for name in sys.modules
            if any(name == prefix or name.startswith(prefix + ".") for prefix in forbidden)
        )
        assert not loaded, f"Supervisor loaded child dependencies: {loaded}"
        """)
    result = subprocess.run(
        [sys.executable, "-I", "-c", probe, str(source)],
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr


async def run(dest: Path, seconds: float = 5) -> DownloadResult:
    return await downloader.download_audio(
        "https://youtu.be/video", dest_dir=dest, cookies_file=None,
        include_live=False, timeout_s=seconds,
    )


_CHILD = """
import json, os, signal, sys, time
from pathlib import Path
stage = Path(json.load(sys.stdin)['dest_dir'])
raw = stage / 'video.webm'
"""


def command(monkeypatch: pytest.MonkeyPatch, script: str) -> None:
    monkeypatch.setattr(downloader, "_COMMAND", (sys.executable, "-c", _CHILD + script))


@pytest.mark.parametrize("cancel", [False, True])
@pytest.mark.parametrize("ignore_term", [False, True])
async def test_cleanup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cancel: bool, ignore_term: bool) -> None:
    monkeypatch.setattr(downloader, "_GRACE_SECONDS", 0.15)
    command(monkeypatch, f"""
raw.write_bytes(b'partial')
if {ignore_term}:
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
leader = os.getpid()
if not os.fork():
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    (stage.parent / 'pids').write_text(f'{{leader}} {{os.getpid()}}')
time.sleep(30)
""")
    task = asyncio.create_task(run(tmp_path, 10 if cancel else 0.75))
    async with asyncio.timeout(4):
        if cancel:
            while not (tmp_path / "pids").exists():
                await asyncio.sleep(0.01)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        else:
            assert await task == DownloadResult(ProbeState.TIMEOUT, None, "download_timeout")
        leader, descendant = map(int, (tmp_path / "pids").read_text().split())
        with pytest.raises(ChildProcessError):
            os.waitpid(leader, os.WNOHANG)
        # Orphans can briefly be zombies until the system reaper collects them.
        while True:
            try:
                if Path(f"/proc/{descendant}/stat").read_text().split()[2] == "Z":
                    break
            except FileNotFoundError:
                break
            await asyncio.sleep(0.01)
    assert not list(tmp_path.rglob("*.webm"))
    command(monkeypatch, """
assert not raw.exists()
raw.write_bytes(b'complete')
print(json.dumps(dict(state='READY', path=str(raw), detail=None)))
""")
    result = await run(tmp_path)
    assert result.path and Path(result.path).read_bytes() == b"complete"


@pytest.mark.parametrize(("script", "error"), [
    ("sys.exit(7)", RuntimeError),
    ("print('invalid')", ValueError),
    ("print('x' * 500000)", ValueError),
    ("raw.touch(); print(json.dumps(dict(state='READY', path=str(raw), detail=None)))", ValueError),
])
async def test_failed_runner(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, script: str, error: type[Exception]) -> None:
    command(monkeypatch, script)
    with pytest.raises(error):
        await run(tmp_path)
    assert not list(tmp_path.iterdir())


async def test_bounded_diagnostics(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
    command(monkeypatch, """
sys.stderr.write('warning' + 'x' * 500000)
print(json.dumps(dict(state='AUTH_REQUIRED', path=None, detail='auth_required')))
""")
    assert (await run(tmp_path)).state is ProbeState.AUTH_REQUIRED
    assert 'warning' in caplog.text and len(caplog.text) < 10000
