import os
from pathlib import Path

# Proje ana dizinini belirle
PROJECT_ROOT = Path("voiceclone")

# Oluşturulacak klasörler
folders = [
    PROJECT_ROOT / "data" / "raw",
    PROJECT_ROOT / "data" / "interim" / "segments",
    PROJECT_ROOT / "data" / "processed",
    PROJECT_ROOT / "data" / "metadata",

    PROJECT_ROOT / "models" / "sovits",
    PROJECT_ROOT / "models" / "logs",

    PROJECT_ROOT / "configs",

    PROJECT_ROOT / "src",

    PROJECT_ROOT / "scripts",
]

# Boş dosyalar
files = [
    PROJECT_ROOT / "README.md",
    PROJECT_ROOT / ".venv/.gitkeep",  # PyCharm kendi oluşturacak ama yer tutsun
    PROJECT_ROOT / "src" / "__init__.py",
    PROJECT_ROOT / "src" / "audio_segment.py",
    PROJECT_ROOT / "src" / "audio_transcribe.py",
    PROJECT_ROOT / "src" / "text_normalize.py",
    PROJECT_ROOT / "src" / "build_metadata.py",
    PROJECT_ROOT / "src" / "train_sovits.py",
    PROJECT_ROOT / "src" / "infer_sovits.py",

    PROJECT_ROOT / "configs" / "sovits_config.yaml",
    PROJECT_ROOT / "configs" / "app_config.yaml",

    PROJECT_ROOT / "scripts" / "run_local_pipeline.py",
]


def create_structure():
    print("📁 Klasör yapısı oluşturuluyor...\n")

    # Klasörleri oluştur
    for folder in folders:
        folder.mkdir(parents=True, exist_ok=True)
        print(f"  + Created folder: {folder}")

    print("\n📄 Boş dosyalar oluşturuluyor...\n")

    # Dosyaları oluştur
    for file in files:
        file.parent.mkdir(parents=True, exist_ok=True)
        file.touch(exist_ok=True)
        print(f"  + Created file: {file}")

    print("\n✅ Proje yapısı başarıyla oluşturuldu!")
    print("📦 Root klasör: voiceclone/")


if __name__ == "__main__":
    create_structure()
