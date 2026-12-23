"""python -m pradolab.ui --root E:\\tgdata [--port 8050] [--open]

Opens a local page (http://127.0.0.1:8050) that charts bars of any recorded or imported symbol and backtests the
strategies in pradolab/backtest/strategies.py on them. The chart library is loaded from unpkg, so the browser needs
internet access.
"""
import argparse
import logging
import threading
import webbrowser

from ..ml.models import missing
from .server import make_server


def fail_stale(root):
    """Runs and trials a killed server or CLI left RUNNING become FAILED (in the background: MLflow loads slowly)."""
    try:
        from ..ml import tracking
        tracking.fail_stale(root)
    except Exception:  # never stop the UI over housekeeping
        logging.getLogger("pradolab.ui").exception("could not mark stale ML runs as failed")


def main():
    p = argparse.ArgumentParser(prog="pradolab.ui")
    p.add_argument("--root", required=True, help="data root (recorded and/or imported trades)")
    p.add_argument("--port", type=int, default=8050)
    p.add_argument("--open", action="store_true", help="open the page in the default browser")
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-7s %(name)s: %(message)s")

    server = make_server(args.root, port=args.port)
    url = f"http://127.0.0.1:{server.server_address[1]}"
    logging.getLogger("pradolab.ui").info("serving %s on %s (Ctrl+C to stop)", args.root, url)
    if not missing():
        threading.Thread(target=fail_stale, args=(args.root,), daemon=True).start()
    if args.open:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
