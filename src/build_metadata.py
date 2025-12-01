from pathlib import Path
from typing import Dict


def write_metadata(
    path_to_text: Dict[Path, str],
    metadata_path: Path,
    project_root: Path,
) -> None:
    """
    SoVITS'e uygun basit bir metadata dosyası yazar.
    Format: relative/path/to/segment.wav|metin
    """
    metadata_path.parent.mkdir(parents=True, exist_ok=True)

    lines = []
    for p, text in path_to_text.items():
        text = (text or "").strip()
        if not text:
            continue

        # Proje köküne göre relative path
        rel_path = p.relative_to(project_root)
        lines.append(f"{rel_path}|{text}")

    # Deterministik olsun diye sırala
    lines.sort()

    with open(metadata_path, "w", encoding="utf-8") as f:
        for line in lines:
            f.write(line + "\n")

    print(f"[metadata] Yazıldı: {metadata_path} (satır sayısı: {len(lines)})")
