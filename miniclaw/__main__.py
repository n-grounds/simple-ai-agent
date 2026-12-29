"""Allow ``python -m miniclaw``."""

from .frontends.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
