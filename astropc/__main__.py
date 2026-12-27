import os
import sys

from .cli import main


if __name__ == "__main__":
    if os.name == "nt":
        # Pipes in Windows PowerShell can otherwise select an ANSI code page.
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    sys.exit(main())
