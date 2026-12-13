"""python -m copylab run | report | status | stop"""

from __future__ import annotations

import asyncio
import logging
import sys
from logging.handlers import RotatingFileHandler

from copylab.config import LOG_DIR, STOP_FILE, ensure_dirs


def setup_logging() -> None:
    ensure_dirs()
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    fh = RotatingFileHandler(LOG_DIR / "copylab.log", maxBytes=20_000_000, backupCount=5, encoding="utf-8")
    fh.setFormatter(fmt)
    root.addHandler(fh)
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    root.addHandler(sh)
    logging.getLogger("httpx").setLevel(logging.WARNING)


def main() -> None:
    cmd = sys.argv[1] if len(sys.argv) > 1 else "status"
    if cmd == "run":
        setup_logging()
        STOP_FILE.unlink(missing_ok=True)
        from copylab.engine import Engine

        asyncio.run(Engine().run())
    elif cmd == "stop":
        ensure_dirs()
        STOP_FILE.write_text("stop")
        print(f"stop requested ({STOP_FILE}); the daemon exits within ~10 s")
    elif cmd == "report":
        from copylab.report import main as report_main

        report_main(sys.argv[2:])
    elif cmd == "status":
        from copylab.report import status

        status()
    else:
        print(__doc__)


if __name__ == "__main__":
    main()
