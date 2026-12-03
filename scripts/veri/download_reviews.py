# ==========================================================================
# download_reviews.py — 1. adım: Steam yorumlarını indir
# --------------------------------------------------------------------------
# Örnek: python scripts/veri/download_reviews.py --game cs2 --per-day-cap 185
# Çıktı: data/<oyun>/raw_reviews.csv
# ==========================================================================

# Program çalıştırılırken terminalden verilen seçenekleri okumayı sağlar.
# Örneğin: --start 2024-07-03 --max-reviews 5000
import argparse

# Python'un modülleri aradığı klasör listesine erişmek için kullanılır.
import sys

# Dosya ve klasör yollarıyla işlem yapmayı sağlar.
from pathlib import Path


# Bu Python dosyasının tam yolunu bulur ve iki seviye üstündeki
# klasörü proje ana klasörü olarak kabul eder.
# Örnek: SteamSense/scripts/fetch.py → SteamSense
# parents[0]: dosyanın bulunduğu klasör; parents[1]: onun üst klasörü.
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Proje ana klasörünü Python'un modül arama listesinin başına ekler.
# Böylece aşağıdaki config ve src modülleri buradan bulunabilir.
sys.path.insert(0, str(PROJECT_ROOT))


# Projenin config.py dosyasından gerekli ayarları alır:
# APP_ID: Steam'de yorumları çekilecek oyunun kimliği.
# DEFAULT_START_DATE: Varsayılan başlangıç tarihi.
# DEFAULT_END_DATE: Varsayılan bitiş tarihi.
# RAW_REVIEWS_PATH: Yorumların kaydedileceği CSV dosyasının yolu.
from config import GAMES, DEFAULT_GAME, get_game

# pandas: günlük indirmede tarih aralığını günlere bölmek ve tabloları birleştirmek için.
import pandas as pd

# Steam yorumlarını getirmek için kullanılan fonksiyonu içe aktarır.
# Yorumları çekme işleminin ayrıntıları src/steam_fetcher.py içindedir.
from src.steam_fetcher import fetch_reviews, PartialFetchError

# Shutil, mevcut ham veri dosyasının yedeğini almak için kullanılır.
import shutil


def fetch_per_day(app_id, args):
    """Tarih aralığını günlere böler; her günden en fazla per_day_cap yorum çeker.

    Toplam yorum sayısı yine --max-reviews ile sınırlıdır. Bir gün yarıda
    kalırsa o ana kadar toplanan bütün günler PartialFetchError ile döner.
    """
    days = pd.date_range(args.start, args.end, freq="D")
    frames = []
    total = 0

    for day in days:
        remaining = args.max_reviews - total
        if remaining <= 0:
            print("Toplam üst sınıra ulaşıldı; kalan günler atlandı.")
            break
        day_text = day.strftime("%Y-%m-%d")
        try:
            day_df = fetch_reviews(
                app_id=app_id,
                start_date=day_text,
                end_date=day_text,
                max_reviews=min(args.per_day_cap, remaining),
                languages=(args.language,),
            )
        except PartialFetchError as error:
            frames.append(error.partial_df)
            collected = pd.concat(frames, ignore_index=True)
            raise PartialFetchError(
                f"{day_text} gününde indirme yarıda kaldı: {error}", collected
            ) from error
        print(f"  {day_text}: {len(day_df)} yorum")
        frames.append(day_df)
        total += len(day_df)

    if not frames:
        return pd.DataFrame()
    out = pd.concat(frames, ignore_index=True)
    if out.empty:
        return out
    return (
        out.drop_duplicates(subset=["review_id"])
           .sort_values("review_date")
           .reset_index(drop=True)
    )


# Programın ana işlemlerini gerçekleştiren fonksiyonu tanımlar.
# Burada tanımlanır; en alttaki main() çağrıldığında çalışır.
def main():

    # Terminalden girilecek seçenekleri tanımlamak ve okumak için
    # bir argüman ayrıştırıcısı oluşturur.
    parser = argparse.ArgumentParser()

    # --game seçeneğiyle hangi oyunun yorumlarının çekileceği seçilir
    # (config.GAMES anahtarları: nms, cs2, helldivers2). Varsayılan: nms.
    parser.add_argument("--game", default=DEFAULT_GAME, choices=sorted(GAMES))

    # --per-day-cap verilirse tarih aralığı günlere bölünür ve her gün için
    # en fazla bu kadar yorum çekilir. Çok yorum alan oyunlarda (ör. CS2)
    # "en yeni yorumlar" sırası, üst sınırı yalnızca son birkaç günle
    # doldurabilir; günlük sınır, iki döneme de yorum düşmesini sağlar.
    parser.add_argument("--per-day-cap", type=int, default=None)

    # --start seçeneğiyle başlangıç tarihi girilmesini sağlar.
    # Girilmezse config.py içindeki varsayılan tarih kullanılır.
    parser.add_argument("--start", default=None)

    # --end seçeneğiyle bitiş tarihi girilmesini sağlar.
    # Girilmezse config.py içindeki varsayılan tarih kullanılır.
    parser.add_argument("--end", default=None)

    # --max-reviews seçeneğiyle istenen yorum üst sınırını alır.
    # type=int, girilen değeri tam sayıya dönüştürür.
    # Değer girilmezse 10000 kullanılır.
    parser.add_argument("--max-reviews", type=int, default=10000)

    # --language seçeneğiyle yorumların dilini alır.
    # Değer girilmezse "english" kullanılır.
    parser.add_argument("--language", default="english")

    # Terminalden gelen seçenekleri okuyup args değişkenine aktarır.
    # Örneğin --start değeri args.start üzerinden okunur.
    # --max-reviews ise args.max_reviews olarak erişilebilir.
    args = parser.parse_args()

    # Seçilen oyunun ayarları; tarih verilmezse oyunun varsayılan penceresi.
    game = get_game(args.game)
    APP_ID = game["app_id"]
    RAW_REVIEWS_PATH = game["raw_path"]
    args.start = args.start or game["start_date"]
    args.end = args.end or game["end_date"]

    # İşlemin başladığını ve seçilen tarih aralığını ekrana yazdırır.
    # f-string sayesinde değişkenlerin değerleri metne yerleştirilir.
    # Buradaki oyun adı sabit yazılmıştır; APP_ID değişirse
    # bu yazı kendiliğinden değişmez.
    print(
        f"{game['name']} (App {APP_ID}) yorumları çekiliyor: "
        f"{args.start} -> {args.end}"
    )

    # Yorumları getiren fonksiyonu aşağıdaki ayarlarla çağırır.
    # Dönen tabloyu (DataFrame) df değişkeninde saklar.
    try:
        if args.per_day_cap:
            df = fetch_per_day(APP_ID, args)
        else:
            df = fetch_reviews(

                # Hangi oyunun yorumlarının çekileceğini belirtir.
                app_id=APP_ID,

                # Kullanılacak başlangıç tarihini fonksiyona gönderir.
                start_date=args.start,

                # Kullanılacak bitiş tarihini fonksiyona gönderir.
                end_date=args.end,

                # İstenen maksimum yorum sayısını fonksiyona gönderir.
                # Gerçekte bulunan yorum sayısı bu değerden az olabilir.
                max_reviews=args.max_reviews,

                # Seçilen dili tek elemanlı bir tuple olarak gönderir.
                # Sondaki virgül, bunun tuple olmasını sağlar.
                languages=(args.language,),
            )
    except PartialFetchError as error:
        # Yeniden denemelere rağmen indirme yarıda kaldı.
        # Mevcut ham veriye dokunmadan, toplananları ayrı bir dosyaya kaydet.
        partial_path = RAW_REVIEWS_PATH.with_name(
            RAW_REVIEWS_PATH.stem + ".partial.csv"
        )
        partial_path.parent.mkdir(parents=True, exist_ok=True)
        error.partial_df.to_csv(partial_path, index=False, encoding="utf-8-sig")
        print(f"HATA: {error}")
        print(f"Toplanan {len(error.partial_df)} yorum kaydedildi: {partial_path}")
        print(f"Mevcut {RAW_REVIEWS_PATH.name} dosyası değiştirilmedi.")
        raise SystemExit(1)

    # Hiç yorum gelmediyse mevcut ham veriyi boş bir dosyayla ezme.
    if df.empty:
        print("Hiç yorum bulunamadı; mevcut dosya değiştirilmedi.")
        raise SystemExit(1)

    # CSV dosyasının kaydedileceği klasörü oluşturur.
    # .parent: dosyanın bulunduğu klasörün yolunu verir.
    # parents=True: eksik üst klasörleri de oluşturur.
    # exist_ok=True: klasör zaten varsa hata vermez.
    RAW_REVIEWS_PATH.parent.mkdir(parents=True, exist_ok=True)

    # Mevcut ham veri varsa üzerine yazmadan önce yedeğini al.
    # (Yalnızca son yedek tutulur: raw_reviews.backup.csv)
    if RAW_REVIEWS_PATH.exists():
        backup_path = RAW_REVIEWS_PATH.with_name(
            RAW_REVIEWS_PATH.stem + ".backup.csv"
        )
        shutil.copy2(RAW_REVIEWS_PATH, backup_path)
        print(f"Önceki dosyanın yedeği: {backup_path}")

    # Yorum tablosunu belirtilen yola CSV dosyası olarak kaydeder.
    # index=False: DataFrame'in satır indeksini dosyaya eklemez.
    # encoding="utf-8-sig": Excel'in UTF-8 karakterleri tanımasını
    # kolaylaştıran BOM işaretli UTF-8 kodlamasını kullanır.
    # Aynı konumda dosya varsa (yedeği alındıktan sonra) üzerine yazar.
    df.to_csv(RAW_REVIEWS_PATH, index=False, encoding="utf-8-sig")

    # len(df) ile tablodaki satır sayısını bulur ve
    # kaç yorum kaydedildiğini ekrana yazdırır.
    print(f"{len(df)} yorum kaydedildi.")

    # CSV dosyasının hangi yola kaydedildiğini ekrana yazdırır.
    print(f"Dosya: {RAW_REVIEWS_PATH}")


# Bu dosya doğrudan çalıştırılmışsa ana fonksiyonu başlatır.
# Başka bir dosyadan import edilmişse main() otomatik çalışmaz.
if __name__ == "__main__":
    main()