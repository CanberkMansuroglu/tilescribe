"""Değerlendirme (evaluation) altyapısı — algoritma doğruluğunu ÖLÇER.

Projedeki tüm eşikler ("0.8 güvenilirlik kapısı", "T konsensüs", harmonik cezası)
gerçek veriyle kalibre edildi ama tekrarlanabilir bir metrik olmadan bir eşiği
kıpırdatmanın neyi bozduğu görülemiyordu. Bu paket, bilinen-doğru (ground truth)
sentetik bir corpus üzerinde slice/no-slice ve tile-boyut doğruluğunu ölçen
deterministik bir harness sağlar; hem regresyon kalkanı hem yeniden-kalibrasyon
zemini olur.
"""

from tilescribe.eval.benchmark import (
    BenchmarkResult,
    CorpusCase,
    build_corpus,
    evaluate_case,
    run_benchmark,
)
from tilescribe.eval.inspect import explain_image

__all__ = [
    "BenchmarkResult",
    "CorpusCase",
    "build_corpus",
    "evaluate_case",
    "explain_image",
    "run_benchmark",
]
