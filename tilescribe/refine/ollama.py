"""Ollama yerel HTTP API istemcisi — Faz 3.3.

Belirsiz tile'ları yerel bir vision-language modeliyle (varsayılan
`qwen2.5vl:7b`) sınıflandırmak için kullanılır. Ollama'nın kurulu ve
`ollama serve` ile ayakta olduğu varsayılır; değilse anlamlı bir hata
mesajıyla nazikçe uyarılır (sessizce çökülmez).

Yeni tek bağımlılık: `requests`.
"""

from __future__ import annotations

import base64
import json
import re
from pathlib import Path

import requests


# Ollama'nın varsayılan yerel adresi ve önerilen model
DEFAULT_HOST = "http://localhost:11434"
DEFAULT_MODEL = "qwen2.5vl:7b"

# Model çağrıları uzun sürebilir (yerel GPU/CPU) — cömert bir timeout
_GENERATE_TIMEOUT = 180
_TAGS_TIMEOUT = 5


class OllamaUnavailableError(RuntimeError):
    """Ollama'ya ulaşılamadığında veya model çekilmemişken fırlatılır.

    Mesajı doğrudan kullanıcıya gösterilebilecek, çözüm öneren bir metindir.
    """


def _hata_mesaji(host: str, model: str, detay: str = "") -> str:
    """Kullanıcıya gösterilecek, çözüm öneren nazik hata metni üret."""
    satirlar = [
        f"Ollama'ya ulaşılamadı ({host}).",
    ]
    if detay:
        satirlar.append(f"Ayrıntı: {detay}")
    satirlar += [
        "Çözüm:",
        "  1) Ollama kurulu değilse: https://ollama.com adresinden kur",
        "  2) Servisi başlat:  ollama serve",
        f"  3) Modeli çek:      ollama pull {model}",
    ]
    return "\n".join(satirlar)


class OllamaClient:
    """Ollama /api/generate ve /api/tags uç noktalarını saran ince istemci.

    HTTP çağrıları tek noktada (`generate`) izole edilir; testler bu sınıf
    yerine aynı arayüze sahip sahte bir nesne enjekte edebilir.
    """

    def __init__(self, model: str = DEFAULT_MODEL, host: str = DEFAULT_HOST) -> None:
        self.model = model
        self.host = host.rstrip("/")

    def is_available(self) -> bool:
        """Servis ayakta VE istenen model çekilmiş mi? (bağlantı hatasında False)

        Model adı `:latest` gibi etiket farklarına toleranslı eşleştirilir.
        """
        try:
            resp = requests.get(f"{self.host}/api/tags", timeout=_TAGS_TIMEOUT)
            resp.raise_for_status()
        except requests.RequestException:
            return False

        try:
            models = resp.json().get("models", [])
        except ValueError:
            return False

        mevcut = {m.get("name", "") for m in models}
        # Tam eşleşme veya etiketsiz kök eşleşmesi (qwen2.5vl:7b ~ qwen2.5vl)
        istenen_kok = self.model.split(":")[0]
        for ad in mevcut:
            if ad == self.model or ad.split(":")[0] == istenen_kok:
                return True
        return False

    def generate(self, prompt: str, images_b64: list[str]) -> str:
        """Modele görselli bir prompt gönder ve ham metin yanıtı döndür.

        Bağlantı/timeout hatalarında OllamaUnavailableError fırlatır.
        """
        payload = {
            "model": self.model,
            "prompt": prompt,
            "images": images_b64,
            "stream": False,
            # Deterministik ve kısa cevap için düşük sıcaklık
            "options": {"temperature": 0.1},
        }
        try:
            resp = requests.post(
                f"{self.host}/api/generate",
                json=payload,
                timeout=_GENERATE_TIMEOUT,
            )
            resp.raise_for_status()
        except requests.RequestException as exc:
            raise OllamaUnavailableError(_hata_mesaji(self.host, self.model, str(exc))) from exc

        try:
            return resp.json().get("response", "")
        except ValueError as exc:
            raise OllamaUnavailableError(
                _hata_mesaji(self.host, self.model, f"geçersiz yanıt: {exc}")
            ) from exc

    def unavailable_message(self) -> str:
        """Servis erişilemezken kullanıcıya gösterilecek hazır uyarı metni."""
        return _hata_mesaji(self.host, self.model)


# --- Yardımcılar ---


def encode_image(path: Path) -> str:
    """Bir PNG dosyasını Ollama `images` alanı için base64 string'e çevir."""
    return base64.b64encode(Path(path).read_bytes()).decode("ascii")


def parse_label_json(text: str) -> list[dict] | None:
    """Model çıktısından JSON etiket dizisini sağlam biçimde ayıkla.

    Model bazen ```json ... ``` blokları veya açıklama metni ekler; bu yüzden
    önce kod bloğu işaretleri temizlenir, sonra ilk `[` ... son `]` arasındaki
    dizi ayrıştırılır. Başarısızsa None döner (çağıran retry/eskalasyon yapar).

    Beklenen şema: [{"tile_number": int, "label": str, "confidence": float}, ...]
    """
    if not text:
        return None

    temiz = text.strip()

    # ```json ... ``` veya ``` ... ``` bloklarını soy
    temiz = re.sub(r"^```(?:json)?\s*", "", temiz)
    temiz = re.sub(r"\s*```$", "", temiz)

    # İlk dizi bloğunu yakala (metin içinde gömülü olabilir)
    start = temiz.find("[")
    end = temiz.rfind("]")
    if start == -1 or end == -1 or end < start:
        return None

    parca = temiz[start : end + 1]
    try:
        veri = json.loads(parca)
    except json.JSONDecodeError:
        return None

    if not isinstance(veri, list):
        return None

    # Yalnızca sözlük öğelerini tut; en azından tile_number olmalı
    sonuc = [d for d in veri if isinstance(d, dict) and "tile_number" in d]
    return sonuc
