#!/usr/bin/env python3
"""CLI kabuğu — Faz 3 manuel cloud cevap uygulayıcı.

Asıl kod `tilescribe.phase3.apply_answers` içindedir. `python
apply_cloud_answers.py ...` kullanımını korumak için ince giriş noktası.
"""

import sys

from tilescribe.phase3.apply_answers import main

if __name__ == "__main__":
    sys.exit(main())
