"""Ollama yerel HTTP API istemcisi — Faz 3.3.

Belirsiz tile'ları yerel bir vision-language modeliyle (varsayılan
`qwen3-vl:8b`) sınıflandırmak için kullanılır. Ollama'nın kurulu ve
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

from tilescribe.config import PHASE3_NUM_CTX, PHASE3_NUM_PREDICT, PHASE3_THINK


# Ollama'nın varsayılan yerel adresi ve önerilen model.
# NOT: Faz 3 (toplu tile isimlendirme) için DÜŞÜNMEYEN bir VLM tercih edilir.
# qwen3-vl:8b "thinking" varyantıdır; thinking KAPATILAMAZ ve her çağrıda binlerce
# token reasoning üretip JSON'ı aç bırakır + çağrı başına ~80-90 sn sürer. Bu yüzden
# varsayılan, doğrudan JSON dönen qwen2.5vl:7b'dir. (İstenirse --model qwen3-vl:8b.)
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

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        host: str = DEFAULT_HOST,
        num_ctx: int = PHASE3_NUM_CTX,
        think: bool = PHASE3_THINK,
        num_predict: int = PHASE3_NUM_PREDICT,
    ) -> None:
        self.model = model
        self.host = host.rstrip("/")
        # Context penceresi: Ollama'nın düşük VRAM-varsayılanını (4096) ez; contact
        # sheet görsel token'ları + JSON çıktısı için yeterli alan bırak.
        self.num_ctx = int(num_ctx)
        # Üretim tavanı: modelin sonsuza dek "düşünmesini"/sayıklamasını engeller.
        self.num_predict = int(num_predict)
        # thinking istenip istenmediği. Model desteklemezse generate_stream otomatik
        # olarak think'siz tekrar dener ve bu bayrağı False'a çeker (bir daha denemez).
        self.think = bool(think)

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
        # Tam eşleşme veya etiketsiz kök eşleşmesi (qwen3-vl:8b ~ qwen3-vl)
        istenen_kok = self.model.split(":")[0]
        for ad in mevcut:
            if ad == self.model or ad.split(":")[0] == istenen_kok:
                return True
        return False

    def _base_options(self) -> dict:
        # Deterministik ve kısa cevap için düşük sıcaklık; num_ctx ile context
        # penceresi büyütülür (aksi halde görsel + çıktı 4096'ya sığmaz);
        # num_predict ile üretim tavanlanır (runaway thinking'e karşı).
        return {
            "temperature": 0.1,
            "num_ctx": self.num_ctx,
            "num_predict": self.num_predict,
        }

    def generate(self, prompt: str, images_b64: list[str]) -> str:
        """Modele görselli bir prompt gönder ve ham metin yanıtı döndür.

        `think` her zaman AÇIKÇA gönderilir: Qwen3-VL gibi modeller Ollama'da
        thinking'i varsayılan AÇIK tutar; kapatmak için `think: false` şarttır
        (yalnız anahtarı atlamak yetmez). Model `think`'i hiç kabul etmezse (400)
        anahtar kaldırılıp bir kez daha denenir. Bağlantı/timeout hatalarında
        OllamaUnavailableError fırlatır.
        """
        payload = {
            "model": self.model,
            "prompt": prompt,
            "images": images_b64,
            "stream": False,
            "think": bool(self.think),
            "options": self._base_options(),
        }
        try:
            resp = requests.post(
                f"{self.host}/api/generate",
                json=payload,
                timeout=_GENERATE_TIMEOUT,
            )
            if resp.status_code == 400 and "think" in payload:
                # Model `think` parametresini kabul etmiyor → anahtarı kaldır, tekrar dene
                payload.pop("think", None)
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

    def generate_stream(self, prompt: str, images_b64: list[str], on_delta=None) -> tuple[str, str]:
        """Görselli prompt'u AKIŞ (stream) olarak üret; parça parça döndür.

        Her parça geldikçe (varsa) `on_delta(kind, text)` çağrılır:
          - kind="thinking": modelin düşünme (reasoning) çıktısı
          - kind="response": asıl yanıt metni

        `think` her zaman AÇIKÇA gönderilir (kapatmak için `think: false` şarttır;
        Qwen3-VL Ollama'da thinking'i varsayılan açık tutar). Model `think`'i hiç
        kabul etmezse (400) anahtar kaldırılıp bir kez daha denenir. Bağlantı/
        timeout hatalarında OllamaUnavailableError fırlatır.

        Döner: (tam_yanit, tam_thinking)  — thinking yoksa boş string.
        """
        return self._stream_once(prompt, images_b64, on_delta, use_think=self.think)

    def _stream_once(self, prompt, images_b64, on_delta, use_think, send_think=True):
        payload = {
            "model": self.model,
            "prompt": prompt,
            "images": images_b64,
            "stream": True,
            "options": self._base_options(),
        }
        if send_think:
            payload["think"] = bool(use_think)

        try:
            resp = requests.post(
                f"{self.host}/api/generate",
                json=payload,
                stream=True,
                timeout=_GENERATE_TIMEOUT,
            )
            # Model `think` parametresini hiç kabul etmiyorsa 400 → anahtarsız tekrar
            if resp.status_code == 400 and send_think:
                resp.close()
                return self._stream_once(
                    prompt, images_b64, on_delta, use_think=use_think, send_think=False
                )
            resp.raise_for_status()
        except requests.RequestException as exc:
            raise OllamaUnavailableError(_hata_mesaji(self.host, self.model, str(exc))) from exc

        yanit_parcalari: list[str] = []
        thinking_parcalari: list[str] = []
        try:
            for satir in resp.iter_lines(decode_unicode=True):
                if not satir:
                    continue
                try:
                    obj = json.loads(satir)
                except ValueError:
                    continue
                if obj.get("error"):
                    raise OllamaUnavailableError(
                        _hata_mesaji(self.host, self.model, str(obj["error"]))
                    )
                dusunce = obj.get("thinking")
                if dusunce:
                    thinking_parcalari.append(dusunce)
                    if on_delta is not None:
                        on_delta("thinking", dusunce)
                parca = obj.get("response")
                if parca:
                    yanit_parcalari.append(parca)
                    if on_delta is not None:
                        on_delta("response", parca)
                if obj.get("done"):
                    break
        except requests.RequestException as exc:
            raise OllamaUnavailableError(_hata_mesaji(self.host, self.model, str(exc))) from exc
        finally:
            resp.close()

        return "".join(yanit_parcalari), "".join(thinking_parcalari)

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
