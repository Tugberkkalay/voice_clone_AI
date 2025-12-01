import re
from typing import Optional

# Opsiyonel ileri seviye bağımlılıklar
try:
    from num2words import num2words
except ImportError:
    num2words = None

try:
    import dateparser
except ImportError:
    dateparser = None


# ---- Basit regexler ----
_WHITESPACE_RE = re.compile(r"\s+")
_MULTI_DOT_RE = re.compile(r"\.{3,}")  # ... → …
_QUOTES_RE = re.compile(r"[“”«»]")

# 0–9 için çok basit Türkçe sayı sözlüğü (basic mod)
_DIGIT_TR = {
    "0": "sıfır",
    "1": "bir",
    "2": "iki",
    "3": "üç",
    "4": "dört",
    "5": "beş",
    "6": "altı",
    "7": "yedi",
    "8": "sekiz",
    "9": "dokuz",
}

# Ay isimleri (tarih okunuşu için)
_MONTH_NAMES_TR = {
    1: "Ocak",
    2: "Şubat",
    3: "Mart",
    4: "Nisan",
    5: "Mayıs",
    6: "Haziran",
    7: "Temmuz",
    8: "Ağustos",
    9: "Eylül",
    10: "Ekim",
    11: "Kasım",
    12: "Aralık",
}


# ===================== #
#  BASIC KATMAN         #
# ===================== #

def normalize_whitespace(text: str) -> str:
    """Baş/son boşlukları ve çoklu boşlukları toparla."""
    text = text.strip()
    text = _WHITESPACE_RE.sub(" ", text)
    return text


def normalize_punctuation(text: str) -> str:
    """Basit noktalama normalize."""
    # fancy tırnakları normale çevir
    text = _QUOTES_RE.sub('"', text)

    # üç ve üzeri noktayı tek "…" yap
    text = _MULTI_DOT_RE.sub("…", text)

    return text


def normalize_basic_digits(text: str) -> str:
    """
    Çok basit sayı normalize:
    - Sadece tek karakterlik 0–9 token'larını Türkçe kelimeye çevirir.
    - "12", "2024" gibi sayılara dokunmaz.
    """
    tokens = text.split()
    out_tokens = []

    for tok in tokens:
        if tok.isdigit() and len(tok) == 1:
            out_tokens.append(_DIGIT_TR.get(tok, tok))
        else:
            out_tokens.append(tok)

    return " ".join(out_tokens)


# ===================== #
#  ADVANCED KATMAN      #
# ===================== #

def _num_to_words_tr(n: int) -> Optional[str]:
    """num2words varsa Türkçe sayıya çevirir, yoksa None döner."""
    if num2words is None:
        return None
    try:
        return num2words(n, lang="tr")
    except Exception:
        return None


def _replace_percentages(text: str) -> str:
    """
    %25 → yüzde yirmi beş
    %3.5 → yüzde üç virgül beş
    """
    pattern = re.compile(r"%\s*([\d]+(?:[.,]\d+)?)")

    def repl(match):
        raw = match.group(1).replace(",", ".")
        try:
            if "." in raw:
                whole, frac = raw.split(".")
                whole_int = int(whole)
                whole_words = _num_to_words_tr(whole_int) or whole
                return f"yüzde {whole_words} virgül {frac}"
            else:
                n = int(raw)
                words = _num_to_words_tr(n) or raw
                return f"yüzde {words}"
        except Exception:
            return match.group(0)

    return pattern.sub(repl, text)


def _replace_currency(text: str) -> str:
    """
    50 TL → elli lira
    25$ → yirmi beş dolar
    499 € → dört yüz doksan dokuz euro
    """
    pattern = re.compile(
        r"\b([\d\.]+)\s*(TL|₺|TRY|\$|USD|€|EUR)\b",
        flags=re.IGNORECASE,
    )

    def repl(match):
        amount_raw = match.group(1)
        currency_raw = match.group(2).upper()

        cleaned = amount_raw.replace(".", "").replace(",", "")
        try:
            n = int(cleaned)
        except ValueError:
            return match.group(0)

        amount_words = _num_to_words_tr(n) or amount_raw

        if currency_raw in ("TL", "₺", "TRY"):
            cur = "lira"
        elif currency_raw in ("USD", "$"):
            cur = "dolar"
        elif currency_raw in ("EUR", "€"):
            cur = "euro"
        else:
            cur = currency_raw.lower()

        return f"{amount_words} {cur}"

    return pattern.sub(repl, text)


def _replace_plain_integers(text: str) -> str:
    """
    Bağımsız tam sayıları okunuşa çevirir:
    5 → beş
    12 → on iki
    2024 → iki bin yirmi dört

    Daha önce yüzde/para olarak işlenmiş pattern'lere dokunmamak için
    sadece \b\d{1,9}\b pattern'lerini yakalar.
    """
    if num2words is None:
        return text

    pattern = re.compile(r"\b\d{1,9}\b")

    def repl(match):
        raw = match.group(0)
        try:
            n = int(raw)
        except ValueError:
            return raw
        words = _num_to_words_tr(n)
        return words or raw

    return pattern.sub(repl, text)


def _replace_dates(text: str) -> str:
    """
    dd.mm.yyyy, dd/mm/yyyy, yyyy-mm-dd gibi tarihleri okunuşa çevirir:
    01.02.2024 → bir Şubat iki bin yirmi dört
    """
    if dateparser is None or num2words is None:
        return text

    # Yaygın tarih formatları
    pattern = re.compile(
        r"\b(\d{1,2}[./]\d{1,2}[./]\d{2,4}|\d{4}-\d{1,2}-\d{1,2})\b"
    )

    def repl(match):
        raw = match.group(1)
        dt = dateparser.parse(
            raw,
            settings={"DATE_ORDER": "DMY"},
        )
        if not dt:
            return raw

        day = dt.day
        month = dt.month
        year = dt.year

        day_words = _num_to_words_tr(day) or str(day)
        year_words = _num_to_words_tr(year) or str(year)
        month_name = _MONTH_NAMES_TR.get(month, str(month))

        # "bir Şubat iki bin yirmi dört"
        return f"{day_words} {month_name} {year_words}"

    return pattern.sub(repl, text)


def normalize_advanced(text: str) -> str:
    """
    Rule-based ileri seviye normalize:
    - Yüzde ifadeleri
    - Para birimleri
    - Bağımsız tam sayılar
    - Tarihler
    """
    original = text

    # Sıralama önemli: önce yüzde ve para, sonra kalmış düz sayılar, sonra tarihler.
    text = _replace_percentages(text)
    text = _replace_currency(text)
    text = _replace_dates(text)
    text = _replace_plain_integers(text)

    # Çok agresif olmamak için istersen burada debug log koyabilirsin.
    # print("ADVANCED NORM:", original, "->", text)
    return text


# ===================== #
#  LLM KATMANI (OPS.)   #
# ===================== #

def normalize_with_llm(text: str) -> str:
    """
    LLM tabanlı normalizasyon.
    Şu an default olarak sadece text'i aynen döndürüyor.

    Kendi OpenAI entegrasyonunu eklemek istersen:
      - openai/azure-openai client kullan
      - aşağıdaki prompt'u kullan
      - sadece normalize edilmiş metni döndür.
    """

    # ---- ÖRNEK PROMPT (Türkçe, TTS odaklı) ----
    # Bu prompt'u kendi LLM çağrında kullanabilirsin:
    #
    # SYSTEM:
    # "Sen, metinleri seslendirmeye uygun hale getiren bir normalizasyon asistansın.
    # Aşağıdaki kurallara MUTLAKA uy:
    # - Türkçe konuşma diline uygun yazım kullan.
    # - Rakamları (örn. 5, 12, 2024, 10.000) TÜRKÇE yazıyla yaz:
    #   5 -> beş, 12 -> on iki, 2024 -> iki bin yirmi dört, 10.000 -> on bin
    # - Yüzde ifadelerini yazıyla yaz:
    #   %25 -> yüzde yirmi beş
    # - Tarihleri okunuşa çevir:
    #   01.02.2024 -> bir Şubat iki bin yirmi dört
    # - Saat ifadelerini okunuşa çevir:
    #   14:30 -> on dört otuz
    # - Para birimlerini yazıyla yaz:
    #   50 TL -> elli lira, 25$ -> yirmi beş dolar, 499 € -> dört yüz doksan dokuz euro
    # - Kısaltmaları anlamı bozulmadan açabilirsin (Dr. -> doktor gibi), ama ZORUNLU DEĞİL.
    # - Metnin anlamını DEĞİŞTİRME.
    # - Metne yorum ekleme, açıklama ekleme.
    # - SADECE normalize edilmiş metni döndür, başka hiçbir şey yazma."
    #
    # USER:
    # "Metin:
    # <BURAYA_ORJINAL_METIN>"
    #
    # Assistant sadece normalize edilmiş metni döndürür.

    # ---- Buraya kendi LLM çağrını ekleyebilirsin ----
    # Örneğin (pseudo-code):
    #
    # from openai import OpenAI
    # import os
    #
    # client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
    # system_prompt = """... yukarıdaki SYSTEM içeriği ..."""
    # user_prompt = f"Metin:\n{text}"
    #
    # response = client.responses.create(
    #     model="gpt-4.1-mini",
    #     input=[
    #         {"role": "system", "content": system_prompt},
    #         {"role": "user", "content": user_prompt},
    #     ],
    # )
    # normalized = response.output[0].content[0].text
    # return normalized.strip()
    #
    # -------------------------------------------------

    # Şimdilik LLM entegrasyonu zorunlu olmadığı için
    # default: hiçbir şey değiştirmeden döndür.
    return text


# ===================== #
#  ANA FONKSİYON        #
# ===================== #

def normalize_text(
    text: str,
    level: str = "basic",          # "basic" | "advanced" | "llm"
    normalize_numbers: bool = False,
) -> str:
    """
    TTS/SoVITS için genel metin normalize pipeline'ı.

    level:
      - "basic"    → whitespace + noktalama + (ops) tek haneli digit
      - "advanced" → basic + rule-based sayı/tarih/para normalizasyonu
      - "llm"      → advanced + LLM ile ince ayar (opsiyonel)

    normalize_numbers:
      - "basic" seviyede sadece 0–9 tek haneli sayıları kelimeye çevirmek için kullanılır.
      - advanced ve llm seviyelerinde genelde True kullanmak mantıklıdır.
    """
    if not text:
        return ""

    # 1) Ortak basic temizlik
    text = normalize_whitespace(text)
    text = normalize_punctuation(text)

    # 2) Basic layer
    if level == "basic":
        if normalize_numbers:
            text = normalize_basic_digits(text)
        return text.strip()

    # 3) Advanced (rule-based)
    if level == "advanced":
        if normalize_numbers:
            text = normalize_basic_digits(text)
        text = normalize_advanced(text)
        return text.strip()

    # 4) LLM (advanced + LLM)
    if level == "llm":
        if normalize_numbers:
            text = normalize_basic_digits(text)
        text = normalize_advanced(text)
        text = normalize_with_llm(text)
        return text.strip()

    # Bilinmeyen level → sadece basic temizlik
    return text.strip()
