#!/usr/bin/env python3
"""CLI kabuğu — Faz 3 belirsiz çözücü.

Asıl kod `tilescribe.refine.resolve` içindedir. `python resolve_uncertain.py ...`
kullanımını korumak için ince giriş noktası.
"""

import sys

from tilescribe.refine.resolve import main

if __name__ == "__main__":
    sys.exit(main())
