"""Command line: `python -m semantic_image_search index|serve`."""

import argparse
from pathlib import Path

from .config import Config


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m semantic_image_search")
    ap.add_argument("--data-dir", type=Path, help="Database and thumbnails folder")
    ap.add_argument(
        "--root", type=Path, help="Photo folder (only needed the first time)"
    )
    ap.add_argument("--model", help="Hugging Face model id")
    sub = ap.add_subparsers(dest="command", required=True)

    p_index = sub.add_parser("index", help="Index new and changed photos")
    p_index.add_argument("--batch-size", type=int, default=64)
    p_index.add_argument("--workers", type=int, help="Decoding processes")
    p_index.add_argument(
        "--json-progress", action="store_true", help="Progress as JSON lines"
    )

    p_serve = sub.add_parser("serve", help="Start the search web app")
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8000)

    args = ap.parse_args(argv)
    config = Config()
    if args.data_dir:
        config.data_dir = args.data_dir.expanduser()
    if args.root:
        config.photo_root = args.root.expanduser()
    if args.model:
        config.model_name = args.model

    if args.command == "index":
        from .indexer import run_index

        run_index(
            config,
            batch_size=args.batch_size,
            workers=args.workers,
            json_progress=args.json_progress,
        )
    elif args.command == "serve":
        import uvicorn

        from .server import create_app

        app = create_app(config)
        print(f"Open http://{args.host}:{args.port}", flush=True)
        uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
