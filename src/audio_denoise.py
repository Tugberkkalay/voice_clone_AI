from pathlib import Path
from typing import Literal

import numpy as np
import librosa

try:
    from scipy.signal import butter, sosfilt
except ImportError:
    butter = None
    sosfilt = None


Mode = Literal["none", "highpass", "spectral_soft"]


def highpass_filter(y, sr: int, cutoff: float = 80.0, order: int = 4):
    """
    80 Hz altını hafifçe keser.
    Konuşma tınısını bozmaz, sadece uğultu / rumble temizler.
    """
    if butter is None or sosfilt is None:
        # SciPy yoksa olduğu gibi geri dön
        return y

    sos = butter(order, cutoff, btype="highpass", fs=sr, output="sos")
    y_f = sosfilt(sos, y)
    return y_f


def spectral_soft_gate(
    y,
    sr: int,
    n_fft: int = 1024,
    hop_length: int = 256,
    noise_percentile: float = 20.0,
    reduction_db: float = 8.0,
):
    """
    Çok hafif bir spectral gating.
    - Noise profilini en düşük enerjili frame'lerden tahmin eder.
    - Eşik altındaki bölgeleri birkaç dB azaltır.
    - Ama konuşmayı agresif şekilde kesmez.

    Bu, “müziği tamamen yok etme” değil,
    “arka planı biraz geri çekme” gibi düşün.
    """
    # STFT
    S = librosa.stft(y, n_fft=n_fft, hop_length=hop_length)
    mag, phase = np.abs(S), np.angle(S)

    power = mag**2

    # Noise profili: zaman ekseni boyunca alt yüzde (örneğin %20) enerji
    noise_profile = np.percentile(power, noise_percentile, axis=1, keepdims=True)

    # Eşik: noise_profile * bir katsayı
    # Enerjisi bu eşiğe çok yakın olan bölgeleri hafif azaltacağız
    eps = 1e-8
    threshold = noise_profile + eps

    # Reduction factor (linear): reduction_db kadar azalt
    reduction_factor = 10 ** (-reduction_db / 20.0)

    # Maske: power < threshold olan yerleri biraz azalt, üstünü bırak
    mask = np.ones_like(power)
    mask[power < threshold] = reduction_factor

    mag_d = mag * np.sqrt(mask)

    S_d = mag_d * np.exp(1j * phase)
    y_d = librosa.istft(S_d, hop_length=hop_length, length=len(y))

    return y_d


def denoise_audio(
    y,
    sr: int,
    mode: Mode = "none",
) :
    """
    Temel denoise entry-point'i.

    mode:
      - "none"          → hiçbir şey yapma
      - "highpass"      → sadece 80 Hz altını kes (rumble temizliği)
      - "spectral_soft" → highpass + çok hafif spectral gating
    """
    if mode == "none":
        return y

    # 1) Hafif high-pass
    y_f = highpass_filter(y, sr, cutoff=80.0, order=4)

    if mode == "highpass":
        return y_f

    # 2) Hafif spectral gating
    if mode == "spectral_soft":
        y_d = spectral_soft_gate(y_f, sr)
        return y_d

    # Beklenmeyen moda düşerse hiç dokunma
    return y
