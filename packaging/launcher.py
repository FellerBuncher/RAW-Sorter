"""Entry point of the Windows app (RAWSorter.exe)."""
import multiprocessing
import os
import sys

if __name__ == "__main__":
    multiprocessing.freeze_support()       # analysis worker processes start through this exe
    if sys.stdout is None:                 # windowed exe used from the command line
        sys.stdout = sys.stderr = open(os.devnull, "w")
    from raw_sorter.__main__ import main
    sys.exit(main())
