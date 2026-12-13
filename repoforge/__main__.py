"""Allow running `python -m repoforge <command>`."""

from repoforge.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
