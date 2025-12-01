import sys
from pathlib import Path
from typing import Dict

# Proje kökünü bul ve src'yi import path'e ekle
PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
sys.path.append(str(SRC_DIR))

from audio_segment import (
    mp3_to_wav,
    load_audio,
    vad_split,
    group_segments,
    save_segments,
)
from audio_transcribe import transcribe_batch
from text_normalize import normalize_text
from build_metadata import write_metadata
from audio_denoise import denoise_audio


RAW_DIR = PROJECT_ROOT / "data" / "raw"
INTERIM_DIR = PROJECT_ROOT / "data" / "interim"
SEGMENTS_ROOT = INTERIM_DIR / "segments"
WAV_TEMP_DIR = INTERIM_DIR / "wav"
METADATA_PATH = PROJECT_ROOT / "data" / "metadata" / "metadata.csv"


def process_all_audio(
    target_sec: float = 12.0,
    min_sec: float = 3.0,
    top_db: int = 40,
) -> None:
    """
    Ham kayıtlar → denoise → segmentler → transkripsiyon → normalizasyon → metadata.csv
    """
    WAV_TEMP_DIR.mkdir(parents=True, exist_ok=True)
    SEGMENTS_ROOT.mkdir(parents=True, exist_ok=True)

    all_pairs: Dict[Path, str] = {}

    audio_files = list(RAW_DIR.glob("*.mp3")) + list(RAW_DIR.glob("*.wav"))

    if not audio_files:
        print(f"[!] {RAW_DIR} içinde mp3/wav bulunamadı.")
        return

    print(f"[+] {len(audio_files)} dosya bulundu.")

    for audio_file in audio_files:
        print(f"\n=== İşleniyor: {audio_file.name} ===")
        base = audio_file.stem

        # 1) MP3 ise WAV'e çevir, WAV ise direkt kullan
        if audio_file.suffix.lower() == ".mp3":
            wav_path = WAV_TEMP_DIR / f"{base}.wav"
            wav_path = mp3_to_wav(audio_file, wav_path)
        else:
            wav_path = audio_file

        # 2) WAV yükle
        y, sr = load_audio(wav_path)

        # 2.1) Hafif denoise (tınıyı bozmadan)
        # mode: "none" | "highpass" | "spectral_soft"
        y = denoise_audio(y, sr, mode="spectral_soft")

        # 3) VAD ile non-silence aralıklarını bul
        intervals = vad_split(y, sr, top_db=top_db)

        # 4) Aralıkları ~target_sec olacak şekilde grupla
        grouped = group_segments(
            intervals,
            sr,
            target_sec=target_sec,
            min_sec=min_sec,
        )

        if not grouped:
            print("  -> Yeterli uzunlukta konuşma segmenti bulunamadı, atlandı.")
            continue

        # 5) Segmentleri kaydet
        file_segment_dir = SEGMENTS_ROOT / base
        segment_paths = save_segments(y, sr, grouped, base, file_segment_dir)

        # 6) Whisper ile batch transcribe
        transcriptions = transcribe_batch(
            segment_paths,
            language="tr",
            model_size="small",
        )

        # Filtre eşikleri
        MIN_TEXT_LEN = 5          # çok kısa (muhtemel gürültü/müzik) segmentleri ele
        MAX_NO_SPEECH_PROB = 0.7  # 0.0 = kesin konuşma, 1.0 = konuşma yok

        # 7) Filtre + normalizasyon + dict'e ekleme
        for p, info in transcriptions.items():
            raw_text = (info.get("text") or "").strip()
            no_speech_prob = float(info.get("no_speech_prob", 0.0))

            # 7.1) Whisper "burada konuşma yok" diyorsa → segmenti at
            if no_speech_prob > MAX_NO_SPEECH_PROB:
                # Debug için açılabilir:
                # print(f"  [skip no_speech] {p.name} (no_speech_prob={no_speech_prob:.2f})")
                continue

            # 7.2) Boş veya çok kısa metinleri ele (müzik / gürültü / anlamsız)
            if not raw_text:
                continue
            if len(raw_text) < MIN_TEXT_LEN:
                # print(f"  [skip short] {p.name} ('{raw_text}')")
                continue

            # 7.3) Normalizasyon
            norm_text = normalize_text(
                raw_text,
                level="advanced",          # "basic" | "advanced" | "llm"
                normalize_numbers=True,
            )
            norm_text = norm_text.strip()
            if not norm_text:
                continue

            all_pairs[p] = norm_text

    # 8) Metadata yaz
    write_metadata(all_pairs, METADATA_PATH, PROJECT_ROOT)


def main():
    print(f"[root] {PROJECT_ROOT}")
    print("[pipeline] Başlıyor...")
    process_all_audio()
    print("[pipeline] Bitti.")


if __name__ == "__main__":
    main()
