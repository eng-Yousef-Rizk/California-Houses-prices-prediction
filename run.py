"""Launch the House Price Regression web application.

Usage
-----
    python run.py                 # development server on http://127.0.0.1:5000
    python run.py --production    # waitress (works on Windows and Linux)
    python run.py --port 8000     # custom port
"""
from __future__ import annotations

import argparse
import os


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the house price regression app")
    parser.add_argument("--host", default=os.environ.get("HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("PORT", "5000")))
    parser.add_argument("--production", action="store_true",
                        help="serve with waitress instead of the Flask development server")
    parser.add_argument("--debug", action="store_true", help="enable the Flask debugger")
    args = parser.parse_args()

    from app import create_app

    application = create_app()

    if args.production:
        from waitress import serve

        print(f"Serving with waitress on http://{args.host}:{args.port}")
        serve(application, host=args.host, port=args.port)
    else:
        print(f"Starting Flask development server on http://{args.host}:{args.port}")
        application.run(host=args.host, port=args.port, debug=args.debug)


if __name__ == "__main__":
    main()
