import io
import json
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

from tldw import download_runner as runner
from tldw.audio import DownloadResult, ProbeState


@pytest.mark.parametrize("state", [
    ProbeState.READY, ProbeState.NOT_READY, ProbeState.RATE_LIMITED,
    ProbeState.AUTH_REQUIRED, ProbeState.UNAVAILABLE, ProbeState.SKIPPED_LIVE,
])
def test_runner_protocol(state: ProbeState, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    request = runner.DownloadRequest(
        url="https://youtu.be/video", dest_dir=tmp_path, cookies_file=tmp_path / "cookies",
        include_live=state is not ProbeState.SKIPPED_LIVE,
    )
    result = DownloadResult(state, str(tmp_path / "video.webm") if state is ProbeState.READY else None, None)

    def download(url: str, *, opts: dict[str, object], dest_dir: Path) -> DownloadResult:
        assert url == request.url and dest_dir == tmp_path
        assert opts["cookiefile"] == str(request.cookies_file)
        assert opts["_tldw_include_live"] is request.include_live
        print("library diagnostic")
        return result

    with patch.object(sys, "stdin", io.StringIO(request.model_dump_json())), patch.object(
        runner, "download_audio", download
    ):
        assert runner.main() == 0
    captured = capsys.readouterr()
    assert runner.RESULT.validate_json(captured.out) == result
    assert "library diagnostic" in captured.err


@pytest.mark.parametrize("payload", ["{", "{}", '{"url": 1}'])
def test_invalid_request(payload: str, capsys: pytest.CaptureFixture[str]) -> None:
    with patch.object(sys, "stdin", io.StringIO(payload)):
        assert runner.main() == 2
    captured = capsys.readouterr()
    assert not captured.out and "Invalid download request" in captured.err


def test_unexpected_exception(capsys: pytest.CaptureFixture[str]) -> None:
    payload = json.dumps(dict(url="video", dest_dir=".", cookies_file=None, include_live=False))
    with patch.object(sys, "stdin", io.StringIO(payload)), patch.object(
        runner, "download_audio", side_effect=RuntimeError("failed")
    ):
        assert runner.main() == 1
    assert not capsys.readouterr().out
