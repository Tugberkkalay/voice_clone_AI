from pathlib import Path


def synthesize(
    text: str,
    model_checkpoint: Path,
    config_path: Path,
    out_path: Path,
):
    """
    Eğitilmiş SoVITS modelini kullanarak:
      metin -> wav üretimi

    Buraya repository'nin inference fonksiyonunu entegre edeceğiz.
    """
    raise NotImplementedError("synthesize() henüz implemente edilmedi.")


if __name__ == "__main__":
    PROJECT_ROOT = Path(__file__).resolve().parents[1]
    CKPT = PROJECT_ROOT / "models" / "sovits" / "latest.pth"
    CONFIG = PROJECT_ROOT / "configs" / "sovits_config.yaml"
    OUT = PROJECT_ROOT / "data" / "processed" / "demo.wav"

    synthesize("Merhaba, bu bir test cümlesidir.", CKPT, CONFIG, OUT)
