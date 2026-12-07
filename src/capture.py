"""Canlı URL'lerden otomatik ekran görüntüsü toplama ve veri artırma modülü."""

from __future__ import annotations

import io
import random
from pathlib import Path
from typing import Optional

from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageOps
from playwright.sync_api import sync_playwright

from src.config import (
    BRAND_CONFIG,
    DATASET_DIR,
    DEMO_PHISHING_DIR,
    RAW_DIR,
    UNKNOWN_DIR,
    UNKNOWN_URLS,
    VIEWPORTS,
)


def _launch_browser(playwright):
    """Sistemde kurulu Chrome veya Edge tarayıcısını headless modda başlatır."""
    for channel in ("chrome", "msedge", None):
        try:
            if channel:
                return playwright.chromium.launch(headless=True, channel=channel)
            return playwright.chromium.launch(headless=True)
        except Exception:
            continue
    raise RuntimeError("Playwright ile başlatılabilecek bir Chromium/Chrome/Edge tarayıcısı bulunamadı.")


def capture_url_screenshot(
    url: str,
    output_path: Optional[Path] = None,
    width: int = 1280,
    height: int = 720,
    timeout_ms: int = 25000,
    wait_after_load_ms: int = 2000,
) -> Image.Image:
    """Verilen canlı URL'nin ekran görüntüsünü alır ve PIL Image olarak döndürür."""
    with sync_playwright() as p:
        browser = _launch_browser(p)
        context = browser.new_context(
            viewport={"width": width, "height": height},
            user_agent=(
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/124.0.0.0 Safari/537.36"
            ),
            locale="tr-TR",
            ignore_https_errors=True,
        )
        page = context.new_page()
        try:
            page.goto(url, wait_until="domcontentloaded", timeout=timeout_ms)
            try:
                page.wait_for_load_state("networkidle", timeout=8000)
            except Exception:
                pass
            page.wait_for_timeout(wait_after_load_ms)
            png_bytes = page.screenshot(full_page=False, type="png")
        finally:
            context.close()
            browser.close()

    img = Image.open(io.BytesIO(png_bytes)).convert("RGB")
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        img.save(output_path, format="PNG")
    return img


def _is_mostly_blank(img: Image.Image) -> bool:
    """Sayfa tamamen boş/beyaz/siyah kaldıysa tespit eder."""
    small = img.resize((64, 64)).convert("L")
    pixels = list(small.getdata())
    mean_val = sum(pixels) / len(pixels)
    variance = sum((p - mean_val) ** 2 for p in pixels) / len(pixels)
    return variance < 25.0


def make_dark_mode_variant(img: Image.Image) -> Image.Image:
    """Açık temalı bir sayfadan karanlık mod (dark mode) benzeri varyasyon üretir."""
    inv = ImageOps.invert(img.convert("RGB"))
    return ImageEnhance.Brightness(inv).enhance(0.88)


def make_browser_framed_variant(img: Image.Image, dark_chrome: bool = False) -> Image.Image:
    """Üste tarayıcı sekme/adres çubuğu, alta Windows görev çubuğu ekleyerek gerçek kullanıcı ekran görüntüsünü simüle eder."""
    w, h = img.size
    top_h = int(h * 0.11)
    bot_h = int(h * 0.06)
    canvas = Image.new("RGB", (w, h + top_h + bot_h), (32, 33, 36) if dark_chrome else (235, 238, 242))
    draw = ImageDraw.Draw(canvas)
    bar_bg = (48, 49, 52) if dark_chrome else (255, 255, 255)
    draw.rounded_rectangle([int(w * 0.12), int(top_h * 0.48), int(w * 0.85), int(top_h * 0.88)], radius=12, fill=bar_bg)
    canvas.paste(img, (0, top_h))
    taskbar_color = (24, 24, 27) if dark_chrome else (224, 229, 236)
    draw.rectangle([0, h + top_h, w, h + top_h + bot_h], fill=taskbar_color)
    return canvas.resize((w, h), Image.Resampling.BILINEAR)


def make_login_region_crops(img: Image.Image) -> list[Image.Image]:
    """Ekran Alıntısı Aracı (Snipping Tool) ile sadece giriş formunun kırpıldığı senaryoları üretir."""
    w, h = img.size
    crops = [
        # Sağ yarı (Instagram, Facebook, LinkedIn vb. iki sütunlu giriş ekranları)
        img.crop((int(w * 0.42), int(h * 0.05), int(w * 0.98), int(h * 0.95))),
        # Merkez kırpma (GitHub, Google, e-Devlet, Netflix vb. ortalı giriş kartları)
        img.crop((int(w * 0.18), int(h * 0.08), int(w * 0.82), int(h * 0.92))),
    ]
    return [c.resize((w, h), Image.Resampling.BILINEAR) for c in crops]


def create_phishing_like_variants(img: Image.Image, num_variants: int = 8, seed: int = 42) -> list[Image.Image]:
    """
    Gerçek bir giriş sayfası ekran görüntüsünden hem oltalama klonlarında hem de
    kullanıcıların kendi tarayıcılarından aldıkları ekran görüntülerinde sık görülen
    varyasyonları (tarayıcı çubuğu, kırpma, karanlık mod, renk/sıkıştırma) üretir.
    """
    rng = random.Random(seed)
    w, h = img.size
    variants: list[Image.Image] = []

    # Deterministik gerçekçi kullanıcı senaryoları
    variants.append(make_browser_framed_variant(img, dark_chrome=False))
    variants.append(make_browser_framed_variant(img, dark_chrome=True))
    variants.extend(make_login_region_crops(img))
    variants.append(make_dark_mode_variant(img))

    remaining = max(0, num_variants - len(variants))
    for i in range(remaining):
        v = img.copy()

        # 1) Hafif kırpma / kaydırma
        if rng.random() < 0.85:
            left = int(w * rng.uniform(0.0, 0.08))
            top = int(h * rng.uniform(0.0, 0.08))
            right = w - int(w * rng.uniform(0.0, 0.08))
            bottom = h - int(h * rng.uniform(0.0, 0.08))
            v = v.crop((left, top, right, bottom)).resize((w, h), Image.Resampling.BILINEAR)

        # 2) Parlaklık / kontrast / doygunluk farkı
        if rng.random() < 0.7:
            v = ImageEnhance.Brightness(v).enhance(rng.uniform(0.85, 1.15))
            v = ImageEnhance.Contrast(v).enhance(rng.uniform(0.85, 1.15))
            v = ImageEnhance.Color(v).enhance(rng.uniform(0.82, 1.18))

        # 3) Saldırganın eklediği ince üst bildirim çubuğu
        if i % 2 == 0:
            draw = ImageDraw.Draw(v)
            bar_h = rng.randint(18, 36)
            bar_color = rng.choice([(245, 245, 245), (255, 244, 214), (232, 240, 254), (30, 30, 30)])
            draw.rectangle([0, 0, w, bar_h], fill=bar_color)

        # 4) Hafif JPEG sıkıştırma
        if rng.random() < 0.5:
            buf = io.BytesIO()
            v.save(buf, format="JPEG", quality=rng.randint(55, 85))
            buf.seek(0)
            v = Image.open(buf).convert("RGB")

        # 5) Çok hafif bulanıklık
        if rng.random() < 0.25:
            v = v.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.3, 0.8)))

        variants.append(v)

    return variants[:num_variants]


def rebuild_dataset_from_raw(variants_per_raw: int = 7) -> dict:
    """Mevcut data/raw klasöründeki ham canlı ekran görüntülerinden veri setini yeniden üretir."""
    DATASET_DIR.mkdir(parents=True, exist_ok=True)
    DEMO_PHISHING_DIR.mkdir(parents=True, exist_ok=True)
    summary = {}

    for brand_raw_dir in sorted(RAW_DIR.iterdir()):
        if not brand_raw_dir.is_dir():
            continue
        brand_key = brand_raw_dir.name
        raw_imgs = sorted(brand_raw_dir.glob("*.png"))
        if not raw_imgs:
            continue

        brand_ds_dir = DATASET_DIR / brand_key
        brand_ds_dir.mkdir(parents=True, exist_ok=True)
        for old_file in brand_ds_dir.glob("*.png"):
            old_file.unlink()

        for idx, raw_path in enumerate(raw_imgs):
            img = Image.open(raw_path).convert("RGB")
            img.save(brand_ds_dir / f"orig_{idx}.png", format="PNG")
            variants = create_phishing_like_variants(
                img, num_variants=variants_per_raw, seed=100 * (idx + 1) + hash(brand_key) % 997
            )
            for v_idx, v_img in enumerate(variants):
                v_img.save(brand_ds_dir / f"var_{idx}_{v_idx}.png", format="PNG")

        total = len(list(brand_ds_dir.glob("*.png")))
        summary[brand_key] = total
        print(f"[OK] {brand_key}: {total} eğitim/test örneği yeniden oluşturuldu.")

    return summary


def collect_live_dataset(variants_per_raw: int = 4) -> dict:
    """
    Tüm markaların canlı giriş sayfalarından farklı çözünürlüklerde ekran görüntüsü çeker,
    eğitim veri setini ve canlı demo sahte sayfalarını oluşturur.
    """
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    DATASET_DIR.mkdir(parents=True, exist_ok=True)
    UNKNOWN_DIR.mkdir(parents=True, exist_ok=True)
    DEMO_PHISHING_DIR.mkdir(parents=True, exist_ok=True)

    summary = {"brands": {}, "unknown": [], "failed": []}

    with sync_playwright() as p:
        browser = _launch_browser(p)

        # 1) Bilinen markaların canlı giriş sayfalarını çek
        for brand_key, info in BRAND_CONFIG.items():
            url = info["login_url"]
            brand_raw_dir = RAW_DIR / brand_key
            brand_ds_dir = DATASET_DIR / brand_key
            brand_raw_dir.mkdir(parents=True, exist_ok=True)
            brand_ds_dir.mkdir(parents=True, exist_ok=True)

            captured_count = 0
            print(f"[INFO] {info['display_name']} ({url}) taranıyor...")

            for vp_idx, vp in enumerate(VIEWPORTS):
                context = browser.new_context(
                    viewport=vp,
                    user_agent=(
                        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                        "AppleWebKit/537.36 (KHTML, like Gecko) "
                        "Chrome/124.0.0.0 Safari/537.36"
                    ),
                    locale="tr-TR",
                    ignore_https_errors=True,
                )
                page = context.new_page()
                try:
                    page.goto(url, wait_until="domcontentloaded", timeout=25000)
                    try:
                        page.wait_for_load_state("networkidle", timeout=7000)
                    except Exception:
                        pass
                    page.wait_for_timeout(1800)

                    png_bytes = page.screenshot(full_page=False, type="png")
                    img = Image.open(io.BytesIO(png_bytes)).convert("RGB")

                    if _is_mostly_blank(img):
                        print(f"  [WARN] {brand_key} ({vp['width']}x{vp['height']}) boş göründü, atlandı.")
                        continue

                    raw_path = brand_raw_dir / f"raw_{vp_idx}_{vp['width']}x{vp['height']}.png"
                    img.save(raw_path, format="PNG")

                    # Ham görseli dataset'e de ekle
                    img.save(brand_ds_dir / f"orig_{vp_idx}.png", format="PNG")

                    # Klon / phishing benzeri varyasyonlar üret
                    variants = create_phishing_like_variants(
                        img, num_variants=variants_per_raw, seed=100 * (vp_idx + 1) + hash(brand_key) % 997
                    )
                    for v_idx, v_img in enumerate(variants):
                        v_img.save(brand_ds_dir / f"var_{vp_idx}_{v_idx}.png", format="PNG")

                    captured_count += 1

                    # İlk başarılı görüntüden demo phishing testi için bir klon sakla
                    if captured_count == 1:
                        demo_clone = create_phishing_like_variants(img, num_variants=1, seed=777)[0]
                        demo_clone.save(DEMO_PHISHING_DIR / f"fake_{brand_key}.png", format="PNG")

                except Exception as exc:
                    print(f"  [ERR] {brand_key} ({vp['width']}x{vp['height']}) alınamadı: {exc}")
                finally:
                    context.close()

            if captured_count > 0:
                total_ds = len(list(brand_ds_dir.glob("*.png")))
                summary["brands"][brand_key] = {"raw": captured_count, "dataset_total": total_ds}
                print(f"  [OK] {brand_key}: {captured_count} canlı çekim, toplam {total_ds} veri örneği.")
            else:
                summary["failed"].append(brand_key)

        # 2) Bilinmeyen / kontrol sayfalarını çek
        for unk_key, url in UNKNOWN_URLS.items():
            print(f"[INFO] Bilinmeyen kontrol sayfası ({unk_key}: {url}) taranıyor...")
            context = browser.new_context(
                viewport={"width": 1280, "height": 720},
                locale="tr-TR",
                ignore_https_errors=True,
            )
            page = context.new_page()
            try:
                page.goto(url, wait_until="domcontentloaded", timeout=20000)
                page.wait_for_timeout(1500)
                png_bytes = page.screenshot(full_page=False, type="png")
                img = Image.open(io.BytesIO(png_bytes)).convert("RGB")
                if not _is_mostly_blank(img):
                    img.save(UNKNOWN_DIR / f"{unk_key}.png", format="PNG")
                    summary["unknown"].append(unk_key)
                    print(f"  [OK] {unk_key} kaydedildi.")
            except Exception as exc:
                print(f"  [ERR] {unk_key} alınamadı: {exc}")
            finally:
                context.close()

        browser.close()

    return summary


if __name__ == "__main__":
    result = collect_live_dataset(variants_per_raw=4)
    print("\n=== VERİ TOPLAMA ÖZETİ ===")
    print(f"Başarılı marka sayısı: {len(result['brands'])}")
    for k, v in result["brands"].items():
        print(f"  - {k}: {v['raw']} canlı, {v['dataset_total']} toplam görsel")
    print(f"Bilinmeyen kontrol sayfaları: {result['unknown']}")
    if result["failed"]:
        print(f"Alınamayan markalar: {result['failed']}")
