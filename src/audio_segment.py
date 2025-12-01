import librosa
import soundfile as sf
from pydub import AudioSegment
from pathlib import Path


SAMPLE_RATE = 16000


def mp3_to_wav(input_path: Path, output_path: Path) -> Path:
    """MP3 → WAV (mono, 16kHz) dönüştür."""
    audio = AudioSegment.from_file(input_path)
    audio = audio.set_channels(1)
    audio = audio.set_frame_rate(SAMPLE_RATE)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    audio.export(output_path, format="wav")
    return output_path


def load_audio(path: Path):
    """wav dosyasını sr=16k ile yükle."""
    y, sr = librosa.load(path, sr=SAMPLE_RATE, mono=True)
    return y, sr


def vad_split(y, sr, top_db=40):
    """
    Librosa tabanlı basit VAD:
    Sessiz kısımları atar, konuşma geçen aralıkları döner.
    """
    intervals = librosa.effects.split(y, top_db=top_db)
    return intervals.tolist()


def group_segments(intervals, sr, target_sec=12.0, min_sec=3.0):
    """
    non-silent parçaları birleştirerek ~12 saniyelik segmentler oluşturur.
    """
    grouped = []
    cur_start = None
    cur_end = None

    target_samples = int(target_sec * sr)
    min_samples = int(min_sec * sr)

    for start, end in intervals:
        if cur_start is None:
            cur_start, cur_end = start, end
            continue

        # mevcut uzunluk
        current_len = cur_end - cur_start
        new_len = end - cur_start

        # yeni chunk eklenirse hedefi aşmıyorsa → ekle
        if new_len <= target_samples:
            cur_end = end
        else:
            # yeterince uzun segment ise kaydet
            if current_len >= min_samples:
                grouped.append((cur_start, cur_end))
            cur_start, cur_end = start, end

    # son segment
    if cur_start is not None:
        final_len = cur_end - cur_start
        if final_len >= min_samples:
            grouped.append((cur_start, cur_end))

    return grouped


def save_segments(y, sr, intervals, basename, out_dir: Path):
    """
    Segmentleri tek tek wav olarak kaydeder.
    """
    out_dir.mkdir(parents=True, exist_ok=True)

    paths = []
    for i, (start, end) in enumerate(intervals):
        segment = y[start:end]
        seg_path = out_dir / f"{basename}_seg_{i:03d}.wav"
        sf.write(seg_path, segment, sr)
        paths.append(seg_path)
    return paths
