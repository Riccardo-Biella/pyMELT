import argparse
import socket
import sys
import threading
import time
import webbrowser

from pymelt_gui.app import create_app, socketio


def _find_free_port(start: int = 5000, end: int = 5050) -> int:
    for port in range(start, end):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind(("127.0.0.1", port))
            except OSError:
                continue
            return port
    raise RuntimeError(f"No free port in [{start}, {end})")


def _open_browser_when_ready(url: str, delay: float = 0.8) -> None:
    def _go():
        time.sleep(delay)
        webbrowser.open(url)
    threading.Thread(target=_go, daemon=True).start()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="pymelt-gui")
    parser.add_argument("--port", type=int, default=None,
                        help="Port to bind (default: first free in 5000-5049).")
    parser.add_argument("--no-browser", action="store_true",
                        help="Do not auto-open the browser.")
    args = parser.parse_args(argv)

    port = args.port if args.port is not None else _find_free_port()
    url = f"http://127.0.0.1:{port}"

    print(f"pyMELT GUI running on {url}  ·  Ctrl+C to stop")

    if not args.no_browser:
        _open_browser_when_ready(url)

    app = create_app()
    socketio.run(
        app,
        host="127.0.0.1",
        port=port,
        debug=False,
        allow_unsafe_werkzeug=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
