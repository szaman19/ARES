"""Module execution entrypoint for ``python -m ares.ext.solver``."""

from ares.ext.solver.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
