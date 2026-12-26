"""Entrypoint for running the Wildfire Risk Radar web prototype."""
from __future__ import annotations

import argparse

from src.server import run_server


def main() -> None:
    parser = argparse.ArgumentParser(description="Запуск веб-прототипа оценки риска лесного пожара")
    parser.add_argument("--host", default="127.0.0.1", help="Адрес прослушивания (по умолчанию 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8000, help="Порт сервера (по умолчанию 8000)")
    args = parser.parse_args()
    run_server(host=args.host, port=args.port)


if __name__ == "__main__":
    main()
