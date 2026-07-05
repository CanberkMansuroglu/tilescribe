#!/usr/bin/env python3
"""CLI kabuğu — `python extract_adjacency.py <run>` kullanımını korur.

Asıl kod `tilescribe` paketindedir (tilescribe/adjacency/extract.py). Bu dosya
yalnızca paket kurulmadan da kök dizinden çalıştırılabilmek için ince bir giriş
noktasıdır.
"""

import sys

from tilescribe.adjacency.extract import main

if __name__ == "__main__":
    sys.exit(main())
