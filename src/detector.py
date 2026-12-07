"""Phishing (Sahte Giriş Sayfası) Tespit Motoru: Siamese CNN Görsel Benzerlik + Domain Doğrulama."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import tldextract
import torch
from PIL import Image

from src.config import (
    BRAND_CONFIG,
    DEFAULT_SIMILARITY_THRESHOLD,
    EMBEDDINGS_PATH,
    METRICS_PATH,
    MODEL_PATH,
)
from src.model import SiameseCNN, get_inference_transform


@dataclass
class DetectionResult:
    verdict: str  # "PHISHING", "SAFE", "UNKNOWN"
    verdict_tr: str
    risk_level: str  # "YÜKSEK", "DÜŞÜK", "ORTA / BİLİNMEYEN"
    matched_brand_key: str
    matched_brand_name: str
    similarity: float
    threshold: float
    submitted_url: str
    extracted_domain: str
    official_domains: list[str]
    domain_matches: bool
    reference_image_path: Optional[str]
    top_matches: list[dict]
    explanation: str


_TLD_EXTRACTOR = tldextract.TLDExtract(suffix_list_urls=())


def extract_registered_domain(url: str) -> str:
    """URL'den kayıtlı alan adını (ör. accounts.google.com -> google.com) çıkarır."""
    cleaned = (url or "").strip()
    if not cleaned:
        return ""
    if "://" not in cleaned:
        cleaned = "https://" + cleaned
    ext = _TLD_EXTRACTOR(cleaned)
    if ext.domain and ext.suffix:
        return f"{ext.domain}.{ext.suffix}".lower()
    return ext.domain.lower()


def is_official_domain(url: str, official_domains: list[str]) -> tuple[bool, str]:
    """Verilen URL'nin markanın resmi domainlerinden biri olup olmadığını kontrol eder."""
    reg_domain = extract_registered_domain(url)
    if not reg_domain:
        return False, ""
    official_registered = {extract_registered_domain(d) for d in official_domains}
    return reg_domain in official_registered, reg_domain


def create_visual_diff_image(img1: Image.Image, img2: Image.Image) -> Image.Image:
    """İki sayfa ekran görüntüsü arasındaki görsel farkı kırmızı ısı haritası olarak üretir."""
    size = (640, 360)
    a = np.asarray(img1.convert("RGB").resize(size), dtype=np.float32)
    b = np.asarray(img2.convert("RGB").resize(size), dtype=np.float32)
    diff = np.mean(np.abs(a - b), axis=2)  # 0..255

    # Orijinal görüntüyü karartıp fark olan bölgeleri kırmızı vurgula
    base = (a * 0.45).astype(np.float32)
    heat = np.zeros_like(base)
    heat[:, :, 0] = np.clip(diff * 2.2, 0, 255)
    heat[:, :, 1] = np.clip(diff * 0.4, 0, 255)
    blended = np.clip(base + heat * 0.75, 0, 255).astype(np.uint8)
    return Image.fromarray(blended)


class PhishingVisualDetector:
    """Eğitilmiş Siamese CNN ve referans marka veritabanı ile sahte giriş sayfası tespiti."""

    def __init__(
        self,
        model_path: Path = MODEL_PATH,
        embeddings_path: Path = EMBEDDINGS_PATH,
        metrics_path: Path = METRICS_PATH,
    ):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.transform = get_inference_transform()

        if not model_path.exists() or not embeddings_path.exists():
            raise FileNotFoundError(
                "Eğitilmiş model veya referans embedding dosyası bulunamadı. Önce `python -m src.train` çalıştırın."
            )

        checkpoint = torch.load(model_path, map_location=self.device, weights_only=True)
        embedding_dim = checkpoint.get("embedding_dim", 128)

        self.model = SiameseCNN(embedding_dim=embedding_dim, pretrained=False).to(self.device)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.eval()

        with open(embeddings_path, "r", encoding="utf-8") as f:
            self.brand_db = json.load(f)

        self.threshold = DEFAULT_SIMILARITY_THRESHOLD
        if metrics_path.exists():
            with open(metrics_path, "r", encoding="utf-8") as f:
                metrics = json.load(f)
                self.threshold = float(metrics.get("optimal_threshold", DEFAULT_SIMILARITY_THRESHOLD))

    @torch.no_grad()
    def get_embedding(self, image: Image.Image) -> np.ndarray:
        """Ekran görüntüsünden L2-normalize 128-boyutlu CNN vektörü üretir."""
        tensor = self.transform(image.convert("RGB")).unsqueeze(0).to(self.device)
        emb = self.model.forward_once(tensor).cpu().numpy()[0]
        norm = np.linalg.norm(emb) + 1e-12
        return emb / norm

    @torch.no_grad()
    def get_query_embeddings(self, image: Image.Image) -> list[np.ndarray]:
        """
        Yüklenen veya canlı çekilen ekran görüntüsünden hem tam görüntü hem de
        tarayıcı üst/alt çubukları kırpılmış görünüm için L2-normalize vektörler üretir.
        """
        rgb = image.convert("RGB")
        w, h = rgb.size
        views = [rgb]
        # Eğer görüntü yeterince büyükse tarayıcı üst çubuğu + görev çubuğu kırpılmış görünüm ekle
        if w >= 400 and h >= 300:
            views.append(rgb.crop((0, int(h * 0.10), w, int(h * 0.95))))

        embs = []
        for v in views:
            tensor = self.transform(v).unsqueeze(0).to(self.device)
            emb = self.model.forward_once(tensor).cpu().numpy()[0]
            norm = np.linalg.norm(emb) + 1e-12
            embs.append(emb / norm)
        return embs

    def detect(
        self,
        image: Image.Image,
        url: str,
        threshold_override: Optional[float] = None,
    ) -> DetectionResult:
        """
        Verilen ekran görüntüsü ve URL için çoklu-prototip görsel benzerlik + alan adı doğrulaması yapar.
        """
        thr = float(threshold_override) if threshold_override is not None else self.threshold
        query_embs = self.get_query_embeddings(image)

        scores: list[dict] = []
        for brand_key, entry in self.brand_db.items():
            protos = entry.get("prototypes") or [entry["embedding"]]
            proto_arr = np.asarray(protos, dtype=np.float32)
            # Tüm sorgu görünümleri ile tüm marka prototipleri arasındaki en yüksek kosinüs benzerliği
            best_brand_sim = max(float(np.max(proto_arr @ q_emb)) for q_emb in query_embs)
            scores.append(
                {
                    "brand_key": brand_key,
                    "display_name": entry["display_name"],
                    "similarity": best_brand_sim,
                    "official_domains": entry["official_domains"],
                    "reference_image": entry.get("reference_image"),
                }
            )

        scores.sort(key=lambda x: x["similarity"], reverse=True)
        best = scores[0]
        best_sim = best["similarity"]
        reg_domain = extract_registered_domain(url)

        # Eğer URL girilmediyse: sadece görsel marka eşleşmesi raporla (yanlışlıkla PHISHING deme)
        if not reg_domain:
            if best_sim >= thr:
                return DetectionResult(
                    verdict="UNKNOWN",
                    verdict_tr=f"GÖRSEL EŞLEŞME: {best['display_name']} (URL Girilmedi)",
                    risk_level="URL BEKLENİYOR",
                    matched_brand_key=best["brand_key"],
                    matched_brand_name=best["display_name"],
                    similarity=best_sim,
                    threshold=thr,
                    submitted_url="(URL girilmedi)",
                    extracted_domain="",
                    official_domains=best["official_domains"],
                    domain_matches=False,
                    reference_image_path=best.get("reference_image"),
                    top_matches=scores[:5],
                    explanation=(
                        f"Görsel **{best['display_name']}** giriş ekranına **%{best_sim * 100:.1f}** oranında benziyor. "
                        f"Güvenli / Phishing kararı verebilmek için sayfanın açıldığı URL'yi de girin "
                        f"(ör. `https://{best['official_domains'][0]}`)."
                    ),
                )

        # Eşik üzerindeki eşleşen markalardan herhangi biri girilen URL'nin resmi sahibiyse onu seç
        matched_entry = best
        domain_ok = False
        for candidate in scores:
            if candidate["similarity"] < thr:
                break
            ok, _ = is_official_domain(url, candidate["official_domains"])
            if ok:
                matched_entry = candidate
                domain_ok = True
                break

        # Girilen domain korunan resmi markalardan birine aitse (Trusted Domain Allowlist — Phishpedia yaklaşımı),
        # örn. linkedin.com ana sayfası yanlışlıkla başka bir markanın phishing'i olarak işaretlenmez.
        if not domain_ok:
            for b_key, b_entry in self.brand_db.items():
                ok, _ = is_official_domain(url, b_entry["official_domains"])
                if ok:
                    own_score = next((s for s in scores if s["brand_key"] == b_key), matched_entry)
                    return DetectionResult(
                        verdict="SAFE",
                        verdict_tr="GÜVENLİ (Doğrulanmış Resmi Marka Alan Adı)",
                        risk_level="DÜŞÜK",
                        matched_brand_key=b_key,
                        matched_brand_name=b_entry["display_name"],
                        similarity=own_score["similarity"],
                        threshold=thr,
                        submitted_url=url,
                        extracted_domain=reg_domain,
                        official_domains=b_entry["official_domains"],
                        domain_matches=True,
                        reference_image_path=b_entry.get("reference_image"),
                        top_matches=scores[:5],
                        explanation=(
                            f"Alan adı (`{reg_domain}`) doğrulanmış resmi **{b_entry['display_name']}** "
                            f"alan adıdır (Trusted Domain). Sayfa farklı bir alt sayfa/ana sayfa düzeninde "
                            f"olsa da oltalama (phishing) saldırısı değildir."
                        ),
                    )

        best_sim = matched_entry["similarity"]

        if best_sim >= thr:
            if domain_ok:
                verdict = "SAFE"
                verdict_tr = "GÜVENLİ (Meşru Giriş Sayfası)"
                risk_level = "DÜŞÜK"
                explanation = (
                    f"Sayfa görsel olarak **{matched_entry['display_name']}** giriş ekranına "
                    f"**%{best_sim * 100:.1f}** oranında benziyor ve alan adı (`{reg_domain}`) "
                    f"markanın resmi alan adı listesiyle eşleşiyor."
                )
            else:
                verdict = "PHISHING"
                verdict_tr = "SAHTE GİRİŞ SAYFASI (PHISHING TESPİT EDİLDİ!)"
                risk_level = "YÜKSEK"
                official_str = ", ".join(matched_entry["official_domains"])
                explanation = (
                    f"Sayfa görsel olarak **{matched_entry['display_name']}** giriş ekranına "
                    f"**%{best_sim * 100:.1f}** oranında benziyor (eşik: %{thr * 100:.1f}), "
                    f"ANCAK alan adı (`{reg_domain or 'bilinmiyor'}`) resmi alan adlarıyla "
                    f"(`{official_str}`) eşleşmiyor! Marka taklidi / oltalama saldırısı tespit edildi."
                )
        else:
            verdict = "UNKNOWN"
            verdict_tr = "BİLİNMEYEN SAYFA (Korunan Markalarla Eşleşmedi)"
            risk_level = "ORTA / BİLİNMEYEN"
            explanation = (
                f"En yakın marka **{matched_entry['display_name']}** (%{best_sim * 100:.1f}), "
                f"ancak benzerlik skoru eşik değerin (%{thr * 100:.1f}) altında. "
                f"Sayfa veritabanındaki bilinen bir giriş ekranını taklit etmiyor."
            )

        return DetectionResult(
            verdict=verdict,
            verdict_tr=verdict_tr,
            risk_level=risk_level,
            matched_brand_key=matched_entry["brand_key"],
            matched_brand_name=matched_entry["display_name"],
            similarity=best_sim,
            threshold=thr,
            submitted_url=url,
            extracted_domain=reg_domain,
            official_domains=matched_entry["official_domains"],
            domain_matches=domain_ok,
            reference_image_path=matched_entry.get("reference_image"),
            top_matches=scores[:5],
            explanation=explanation,
        )
