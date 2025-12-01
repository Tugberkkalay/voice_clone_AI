from pathlib import Path
from typing import List, Dict, Optional, Tuple

import whisper

# Whisper modelini global cache olarak tutacağız
_WHISPER_MODEL = None


def get_whisper_model(model_size: str = "small"):
    """
    Whisper modelini lazy-load eder.
    Aynı process içinde tekrar tekrar load etmeyelim diye global cache kullanıyoruz.
    """
    global _WHISPER_MODEL
    if _WHISPER_MODEL is None:
        print(f"[Whisper] Loading model: {model_size}")
        _WHISPER_MODEL = whisper.load_model(model_size)
    return _WHISPER_MODEL


def _transcribe_internal(
    model,
    audio_path: Path,
    language: str,
    fp16: bool,
) -> Tuple[str, float]:
    """
    Tek bir dosya için:
    - text
    - ortalama no_speech_prob
    döner.
    """
    result = model.transcribe(
        str(audio_path),
        language=language,
        fp16=fp16,
        # no_speech_threshold'ı biz üstte kullanacağız,
        # burada Whisper'ın raw no_speech_prob üretmesine izin veriyoruz.
    )

    text = (result.get("text") or "").strip()

    segments = result.get("segments") or []
    if not segments:
        # segment yoksa "konuşma yok" gibi düşün → prob=1.0
        avg_no_speech = 1.0
    else:
        probs = [float(s.get("no_speech_prob", 0.0)) for s in segments]
        avg_no_speech = sum(probs) / len(probs)

    return text, avg_no_speech


def transcribe_file(
    audio_path: Path,
    language: str = "tr",
    model_size: str = "small",
    fp16: Optional[bool] = None,
) -> Dict[str, float]:
    """
    Tek bir ses dosyasını (wav) Whisper ile transcribe eder.
    Dönen dict:
    {
      "text": "metin",
      "no_speech_prob": 0.123
    }
    """
    model = get_whisper_model(model_size=model_size)

    if fp16 is None:
        try:
            import torch
            fp16 = torch.cuda.is_available()
        except Exception:
            fp16 = False

    text, avg_no_speech = _transcribe_internal(model, audio_path, language, fp16)

    return {
        "text": text,
        "no_speech_prob": avg_no_speech,
    }


def transcribe_batch(
    audio_paths: List[Path],
    language: str = "tr",
    model_size: str = "small",
    fp16: Optional[bool] = None,
) -> Dict[Path, Dict[str, float]]:
    """
    Birden fazla segmenti sırayla transcribe eder.
    Sonuç: {Path: {"text": str, "no_speech_prob": float}} dict'i döner.
    """
    from tqdm import tqdm

    model = get_whisper_model(model_size=model_size)

    if fp16 is None:
        try:
            import torch
            fp16 = torch.cuda.is_available()
        except Exception:
            fp16 = False

    results: Dict[Path, Dict[str, float]] = {}

    for p in tqdm(audio_paths, desc="Whisper transcribing", unit="seg"):
        text, avg_no_speech = _transcribe_internal(model, p, language, fp16)
        results[p] = {
            "text": text,
            "no_speech_prob": avg_no_speech,
        }

    return results
