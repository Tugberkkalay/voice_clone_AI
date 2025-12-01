from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

import librosa


SAMPLE_RATE = 16000
N_MELS = 80


# ============================
#  METADATA & TOKENIZER
# ============================

def load_metadata(
    project_root: Path,
    metadata_path: Path,
    max_items: int = 64,
) -> List[Tuple[Path, str]]:
    """
    metadata.csv format:
      relative/path/to/segment.wav|metin

    Çıktı:
      [(absolute_path, text), ...]
    """
    items: List[Tuple[Path, str]] = []

    if not metadata_path.exists():
        raise FileNotFoundError(f"Metadata bulunamadı: {metadata_path}")

    with metadata_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rel_path_str, text = line.split("|", 1)
            except ValueError:
                print(f"[WARN] Geçersiz metadata satırı (skip): {line}")
                continue

            audio_path = project_root / rel_path_str
            items.append((audio_path, text.strip()))
            if len(items) >= max_items:
                break

    if not items:
        raise RuntimeError("Metadata'dan hiç örnek okunamadı.")

    print(f"[metadata] Yüklendi: {len(items)} örnek")
    return items


class SimpleCharTokenizer:
    """
    Çok basit char-level tokenizer.

    - pad_id = 0
    - Diğer karakterler 1..N
    """

    def __init__(self, texts: List[str]):
        chars = set()
        for t in texts:
            chars.update(list(t))

        # pad id = 0
        self.pad_id = 0
        self.chars = sorted(chars)
        self.char2id = {ch: i + 1 for i, ch in enumerate(self.chars)}
        self.id2char = {i + 1: ch for i, ch in enumerate(self.chars)}

        print(f"[tokenizer] Vocab size (chars): {self.vocab_size}")

    @property
    def vocab_size(self) -> int:
        return len(self.chars) + 1  # + pad

    def encode(self, text: str) -> torch.Tensor:
        ids = [self.char2id.get(ch, self.pad_id) for ch in text]
        if not ids:
            ids = [self.pad_id]
        return torch.tensor(ids, dtype=torch.long)


# ============================
#  AUDIO → MEL
# ============================

def load_audio(path: Path, sr: int = SAMPLE_RATE) -> np.ndarray:
    y, _ = librosa.load(path, sr=sr, mono=True)
    return y


def audio_to_mel(
    y: np.ndarray,
    sr: int = SAMPLE_RATE,
    n_fft: int = 1024,
    hop_length: int = 256,
    n_mels: int = N_MELS,
) -> torch.Tensor:
    """
    Basit mel-spectrogram (power -> dB).
    Çıktı: (n_mels, T) tensörü (float32).
    """
    S = librosa.feature.melspectrogram(
        y=y,
        sr=sr,
        n_fft=n_fft,
        hop_length=hop_length,
        n_mels=n_mels,
        power=2.0,
    )
    S_db = librosa.power_to_db(S, ref=np.max)
    S_norm = (S_db + 80.0) / 80.0  # yaklaşık [0, 1] aralığına çek
    mel = torch.tensor(S_norm, dtype=torch.float32)
    return mel  # (n_mels, T)



# ============================
#  DATASET & COLLATE
# ============================

class VoiceDataset(Dataset):
    def __init__(self, items: List[Tuple[Path, str]], tokenizer: SimpleCharTokenizer):
        self.items = items
        self.tokenizer = tokenizer

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx: int):
        audio_path, text = self.items[idx]

        if not audio_path.exists():
            raise FileNotFoundError(f"Ses dosyası yok: {audio_path}")

        y = load_audio(audio_path, sr=SAMPLE_RATE)
        mel = audio_to_mel(y, sr=SAMPLE_RATE)  # (n_mels, T)

        text_ids = self.tokenizer.encode(text)  # (L,)

        return {
            "mel": mel,
            "text_ids": text_ids,
            "audio_path": str(audio_path),
            "text": text,
        }


def collate_fn(batch, pad_id: int = 0):
    """
    Batch içindeki değişken uzunluklu mel ve textleri pad'ler.

    Dönüş:
      mel_batch: (B, n_mels, T_max)
      mel_lengths: (B,)
      text_batch: (B, L_max)
      text_lengths: (B,)
      audio_paths: list[str]
      texts: list[str]
    """
    mels = [b["mel"] for b in batch]
    text_ids_list = [b["text_ids"] for b in batch]
    audio_paths = [b["audio_path"] for b in batch]
    texts = [b["text"] for b in batch]

    # Mel pad
    n_mels = mels[0].shape[0]
    mel_lengths = torch.tensor([m.shape[1] for m in mels], dtype=torch.long)
    T_max = int(mel_lengths.max())

    mel_batch = torch.zeros(len(mels), n_mels, T_max, dtype=torch.float32)
    for i, m in enumerate(mels):
        T = m.shape[1]
        mel_batch[i, :, :T] = m

    # Text pad
    text_lengths = torch.tensor([t.shape[0] for t in text_ids_list], dtype=torch.long)
    L_max = int(text_lengths.max())

    text_batch = torch.full(
        (len(text_ids_list), L_max),
        pad_id,
        dtype=torch.long,
    )
    for i, t in enumerate(text_ids_list):
        L = t.shape[0]
        text_batch[i, :L] = t

    return {
        "mel": mel_batch,
        "mel_lengths": mel_lengths,
        "text_ids": text_batch,
        "text_lengths": text_lengths,
        "audio_paths": audio_paths,
        "texts": texts,
    }


# ============================
#  DUMMY MODEL (sanity check)
# ============================

class DummyTTS(nn.Module):
    """
    Sadece pipeline testi için küçük bir model.

    text_ids -> embedding -> GRU -> son hidden -> (B, n_mels) ->
    zaman boyutuna T_max kadar tekrar -> (B, n_mels, T_max)
    ve gerçek mel ile L1 loss hesaplıyoruz.
    """

    def __init__(self, vocab_size: int, n_mels: int, hidden_size: int = 128):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, hidden_size)
        self.encoder = nn.GRU(hidden_size, hidden_size, batch_first=True)
        self.proj = nn.Linear(hidden_size, n_mels)

    def forward(self, text_ids, text_lengths, mel_lengths):
        """
        text_ids: (B, L_max)
        text_lengths: (B,)
        mel_lengths: (B,)
        """
        B, L_max = text_ids.shape

        emb = self.embedding(text_ids)  # (B, L_max, H)
        out, _ = self.encoder(emb)      # (B, L_max, H)

        # Her örnek için gerçek uzunluktaki son timestep'i al
        idx = (text_lengths - 1).clamp(min=0)  # (B,)
        last_hidden = out[torch.arange(B), idx]  # (B, H)

        base = self.proj(last_hidden)  # (B, n_mels)

        T_max = int(mel_lengths.max())
        # (B, n_mels, T_max) - her zaman frame'i aynı vektörle doldur
        mel_pred = base.unsqueeze(-1).repeat(1, 1, T_max)
        return mel_pred


# ============================
#  SANITY CHECK TRAINING LOOP
# ============================

def run_sanity_check(
    project_root: Path,
    metadata_path: Path,
    batch_size: int = 4,
    max_items: int = 16,
    device: str = "cpu",
):
    print(f"[sanity] project_root = {project_root}")
    print(f"[sanity] metadata    = {metadata_path}")

    items = load_metadata(project_root, metadata_path, max_items=max_items)
    texts = [t for _, t in items]

    tokenizer = SimpleCharTokenizer(texts)
    dataset = VoiceDataset(items, tokenizer)

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=lambda b: collate_fn(b, pad_id=tokenizer.pad_id),
    )

    model = DummyTTS(
        vocab_size=tokenizer.vocab_size,
        n_mels=N_MELS,
        hidden_size=128,
    ).to(device)

    optim = torch.optim.Adam(model.parameters(), lr=1e-3)

    model.train()

    for batch_idx, batch in enumerate(loader):
        mel = batch["mel"].to(device)               # (B, n_mels, T_max)
        mel_lengths = batch["mel_lengths"].to(device)
        text_ids = batch["text_ids"].to(device)     # (B, L_max)
        text_lengths = batch["text_lengths"].to(device)

        print(f"\n[batch {batch_idx}]")
        print(f"  mel.shape         = {mel.shape}")
        print(f"  mel_lengths       = {mel_lengths}")
        print(f"  text_ids.shape    = {text_ids.shape}")
        print(f"  text_lengths      = {text_lengths}")

        # Forward
        mel_pred = model(text_ids, text_lengths, mel_lengths)
        print(f"  mel_pred.shape    = {mel_pred.shape}")

        # Loss (sadece pipeline testi için)
        loss = F.l1_loss(mel_pred, mel)
        print(f"  loss              = {loss.item():.4f}")

        # Backward
        optim.zero_grad()
        loss.backward()
        optim.step()

        # Sadece 2–3 batch test etmek yeterli
        if batch_idx >= 2:
            break

    print("\n[sanity] Tamamlandı. Shapes ve loss düzgün ise pipeline sağlam demektir.")


if __name__ == "__main__":
    PROJECT_ROOT = Path(__file__).resolve().parents[1]
    METADATA_PATH = PROJECT_ROOT / "data" / "metadata" / "metadata.csv"

    device = "cpu"  # CPU sanity check
    run_sanity_check(PROJECT_ROOT, METADATA_PATH, batch_size=4, max_items=16, device=device)
