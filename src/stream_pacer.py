# ==========================================================================
# stream_pacer.py — Cevapları tek tip, akıcı hızda ekrana yazdırma
# --------------------------------------------------------------------------
# Arka plandaki chatbot cevabı ne hızda üretirse üretsin (Python sonucu bir
# anda, Gemma cümle cümle), arayüz metni sabit ve akıcı bir hızla açar.
# Böylece Gemma'lı ve Gemma'sız bütün cevaplar ChatGPT'deki gibi aynı
# şekilde "akarak" görünür. Saf fonksiyondur; Streamlit'e bağlı değildir.
# Kullanan: app.py (watch_chat_job)
# ==========================================================================

# Normal yazma hızı (karakter/saniye). ~250 karakter/sn, sohbet yapay
# zekalarının akış hızına yakındır.
BASE_CHARS_PER_SECOND = 250.0

# Cevap çok uzunsa (ör. tablo) hız artar; cevabın tamamı yaklaşık en fazla
# bu kadar saniyede yazılır. Böylece uzun cevaplarda kullanıcı beklemez.
# (1000 karaktere kadar hız sabittir: 1000 / 250 = 4 sn.)
MAX_CATCH_UP_SECONDS = 4.0

# Arayüz bir an takılsa bile tek adımda açılacak en uzun süre (saniye).
MAX_TICK_SECONDS = 0.25


def _common_prefix_length(a: str, b: str) -> int:
    limit = min(len(a), len(b))
    i = 0
    while i < limit and a[i] == b[i]:
        i += 1
    return i


def next_reveal(shown: int, target: str, elapsed: float) -> int:
    """Bu adımda ekranda kaç karakter görüneceğini döndürür.

    shown: şu an görünen karakter sayısı
    target: arka planın o ana kadar ürettiği metnin tamamı
    elapsed: önceki adımdan beri geçen süre (saniye)
    """
    shown = max(0, min(shown, len(target)))
    backlog = len(target) - shown
    if backlog <= 0:
        return shown
    elapsed = max(0.0, min(elapsed, MAX_TICK_SECONDS))
    rate = max(BASE_CHARS_PER_SECOND, len(target) / MAX_CATCH_UP_SECONDS)
    end = min(len(target), shown + max(1, int(round(rate * elapsed))))
    # Kelimeyi ortasından kesme: sonraki boşluğa kadar tamamla
    # (en fazla 20 karakter ileri bakılır; uzun bağlantılar takılmasın).
    if end < len(target) and not target[end - 1].isspace():
        for j in range(end, min(len(target), end + 20)):
            if target[j].isspace():
                end = j
                break
    return end


def reconcile(shown_text: str, target: str) -> int:
    """Hedef metin değiştiyse (ör. Gemma cevabı filtrelendi) görünen kısmı
    yeni metinle ortak olan başlangıca kadar geri alır."""
    if target.startswith(shown_text):
        return len(shown_text)
    return _common_prefix_length(shown_text, target)
