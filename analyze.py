#!/usr/bin/env python3
"""CLI kabuğu — `python analyze.py <girdi>` kullanımını korur.

Asıl kod `tilescribe` paketindedir (tilescribe/analyze.py). Bu dosya yalnızca
paket kurulmadan da kök dizinden çalıştırılabilmek için ince bir giriş noktasıdır.
"""

import sys

from tilescribe.analyze import main

if __name__ == "__main__":
    sys.exit(main())
