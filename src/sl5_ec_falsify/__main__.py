"""Allow `uv run python -m sl5_ec_falsify <command>` execution."""

from sl5_ec_falsify.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
