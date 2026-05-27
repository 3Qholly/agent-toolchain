"""
DeerFlow Web Application
Flask-based web visualization interface for the DeerFlow skill toolchain.
"""

import os
import sys
from pathlib import Path

from flask import Flask

# Fix Windows GBK encoding for Rich console (emoji support)
if sys.platform == "win32":
    os.environ.setdefault("PYTHONIOENCODING", "utf-8")
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")


def create_app() -> Flask:
    app = Flask(
        __name__,
        static_folder="static",
        template_folder="templates",
    )
    app.config["MAX_CONTENT_LENGTH"] = 50 * 1024 * 1024  # 50 MB

    upload_dir = Path(__file__).parent / "uploads"
    upload_dir.mkdir(exist_ok=True)
    app.config["UPLOAD_FOLDER"] = str(upload_dir)

    from .routes import bp
    app.register_blueprint(bp)

    return app


def main():
    """Entry point for deerflow-web console script."""
    app = create_app()
    port = int(os.environ.get("PORT", 5000))
    print(f"\n  DeerFlow Web UI starting at http://localhost:{port}\n")
    app.run(host="0.0.0.0", port=port, debug=True)


if __name__ == "__main__":
    main()
