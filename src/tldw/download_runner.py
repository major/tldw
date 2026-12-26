"""One yt-dlp invocation. Only the result belongs on stdout."""

import logging
import sys
from contextlib import redirect_stdout

from pydantic import ValidationError

from tldw.audio import build_audio_ydl_opts, download_audio
from tldw.download_protocol import RESULT, DownloadRequest
from tldw.download_protocol import DownloadResult as DownloadResult


def main() -> int:
    """Read one request from stdin and write its encoded result to stdout."""
    try:
        request = DownloadRequest.model_validate_json(sys.stdin.read())
    except ValidationError:
        print("Invalid download request", file=sys.stderr)
        return 2

    try:
        with redirect_stdout(sys.stderr):
            opts = build_audio_ydl_opts(
                request.dest_dir, cookies_file=request.cookies_file,
                include_live=request.include_live,
            )
            result = download_audio(request.url, opts=opts, dest_dir=request.dest_dir)
        print(RESULT.dump_json(result).decode())
    except Exception:
        logging.exception("Download runner failed")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
