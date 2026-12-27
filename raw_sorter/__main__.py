"""`python -m raw_sorter` opens the app; with arguments it runs the CLI."""
import multiprocessing
import sys


def main() -> int:
    multiprocessing.freeze_support()
    if len(sys.argv) > 1:
        from .cli import main as cli_main
        return cli_main()
    from .gui.app import run
    return run()


if __name__ == "__main__":
    sys.exit(main())
