"""Siamese CNN eğitim, değerlendirme, grafik üretimi ve referans embedding veritabanı oluşturma scripti."""

from __future__ import annotations

import json
import random
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
from PIL import Image
from sklearn.decomposition import PCA
from sklearn.metrics import (
    accuracy_score,
    auc,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_curve,
)
from torch.utils.data import DataLoader, Dataset

from src.config import (
    ARTIFACTS_DIR,
    BRAND_CONFIG,
    DATASET_DIR,
    EMBEDDING_DIM,
    EMBEDDINGS_PATH,
    METRICS_PATH,
    MODEL_PATH,
    PLOTS_DIR,
    RAW_DIR,
    UNKNOWN_DIR,
)
from src.model import (
    CosineContrastiveLoss,
    SiameseCNN,
    get_inference_transform,
    get_train_transform,
)


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class PairDataset(Dataset):
    """Siamese CNN için (görüntü1, görüntü2, etiket) çiftleri veri seti."""

    def __init__(self, pairs: list[tuple[Path, Path, int]], transform):
        self.pairs = pairs
        self.transform = transform

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int):
        p1, p2, label = self.pairs[idx]
        img1 = Image.open(p1).convert("RGB")
        img2 = Image.open(p2).convert("RGB")
        return (
            self.transform(img1),
            self.transform(img2),
            torch.tensor(float(label), dtype=torch.float32),
        )


def load_brand_images() -> tuple[dict[str, list[Path]], list[Path]]:
    """Veri setindeki marka klasörlerini ve bilinmeyen sayfaları yükler."""
    brand_images: dict[str, list[Path]] = {}
    if not DATASET_DIR.exists():
        raise FileNotFoundError(f"Veri seti dizini bulunamadı: {DATASET_DIR}")

    for brand_dir in sorted(DATASET_DIR.iterdir()):
        if not brand_dir.is_dir():
            continue
        imgs = sorted(brand_dir.glob("*.png"))
        if len(imgs) >= 4:
            brand_images[brand_dir.name] = imgs

    unknown_imgs = sorted(UNKNOWN_DIR.glob("*.png")) if UNKNOWN_DIR.exists() else []
    if len(brand_images) < 2:
        raise RuntimeError("Eğitim için en az 2 marka klasörü ve görselleri gereklidir.")
    return brand_images, unknown_imgs


def split_train_test(
    brand_images: dict[str, list[Path]], test_ratio: float = 0.25, seed: int = 42
) -> tuple[dict[str, list[Path]], dict[str, list[Path]]]:
    """Her markanın görsellerini veri sızıntısı olmayacak şekilde eğitim ve test olarak ayırır."""
    rng = random.Random(seed)
    train_map: dict[str, list[Path]] = {}
    test_map: dict[str, list[Path]] = {}

    for brand, imgs in brand_images.items():
        shuffled = list(imgs)
        rng.shuffle(shuffled)
        n_test = max(2, int(len(shuffled) * test_ratio))
        test_map[brand] = shuffled[:n_test]
        train_map[brand] = shuffled[n_test:]
    return train_map, test_map


def build_pairs(
    brand_map: dict[str, list[Path]],
    unknown_imgs: list[Path],
    pos_per_brand: int = 24,
    seed: int = 42,
) -> list[tuple[Path, Path, int]]:
    """Dengeli pozitif (aynı marka=1) ve negatif (farklı marka/bilinmeyen=0) çiftler üretir."""
    rng = random.Random(seed)
    brands = list(brand_map.keys())
    pairs: list[tuple[Path, Path, int]] = []

    for brand in brands:
        imgs = brand_map[brand]
        if len(imgs) < 2:
            continue

        # Pozitif çiftler (aynı markanın farklı ekran görüntüleri/varyasyonları)
        all_pos = [(imgs[i], imgs[j]) for i in range(len(imgs)) for j in range(i + 1, len(imgs))]
        rng.shuffle(all_pos)
        chosen_pos = all_pos[:pos_per_brand]
        for a, b in chosen_pos:
            pairs.append((a, b, 1))

        # Negatif çiftler (farklı markalar veya bilinmeyen sayfalar)
        other_brands = [b for b in brands if b != brand]
        for _ in range(len(chosen_pos)):
            a = rng.choice(imgs)
            if unknown_imgs and rng.random() < 0.2:
                b = rng.choice(unknown_imgs)
            else:
                ob = rng.choice(other_brands)
                b = rng.choice(brand_map[ob])
            pairs.append((a, b, 0))

    rng.shuffle(pairs)
    return pairs


@torch.no_grad()
def evaluate_pairs(
    model: SiameseCNN, loader: DataLoader, device: torch.device, criterion: CosineContrastiveLoss
) -> tuple[float, np.ndarray, np.ndarray]:
    model.eval()
    total_loss = 0.0
    all_sims: list[float] = []
    all_labels: list[int] = []

    for x1, x2, y in loader:
        x1, x2, y = x1.to(device), x2.to(device), y.to(device)
        e1, e2 = model(x1, x2)
        loss = criterion(e1, e2, y)
        total_loss += loss.item() * y.size(0)
        sims = torch.nn.functional.cosine_similarity(e1, e2).cpu().numpy()
        all_sims.extend(sims.tolist())
        all_labels.extend(y.cpu().numpy().astype(int).tolist())

    avg_loss = total_loss / max(1, len(all_labels))
    return avg_loss, np.asarray(all_sims), np.asarray(all_labels)


def save_plots(
    train_losses: list[float],
    val_losses: list[float],
    test_sims: np.ndarray,
    test_labels: np.ndarray,
    threshold: float,
    fpr: np.ndarray,
    tpr: np.ndarray,
    roc_auc: float,
    cm: np.ndarray,
    pca_points: np.ndarray,
    pca_labels: list[str],
) -> None:
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")

    # 1) Eğitim & Doğrulama Loss Grafiği
    plt.figure(figsize=(7, 4.5))
    epochs = range(1, len(train_losses) + 1)
    plt.plot(epochs, train_losses, marker="o", label="Eğitim Kaybı (Train Loss)", linewidth=2)
    plt.plot(epochs, val_losses, marker="s", label="Test Kaybı (Val/Test Loss)", linewidth=2)
    plt.title("Siamese CNN Eğitim Süreci (Cosine Contrastive Loss)")
    plt.xlabel("Epoch")
    plt.ylabel("Kayıp (Loss)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "training_loss.png", dpi=150)
    plt.close()

    # 2) ROC Eğrisi
    plt.figure(figsize=(6.5, 5))
    plt.plot(fpr, tpr, color="#1f77b4", lw=2.5, label=f"Siamese CNN (AUC = {roc_auc:.4f})")
    plt.plot([0, 1], [0, 1], color="gray", linestyle="--", lw=1.2, label="Rastgele Sınıflandırıcı")
    plt.title("ROC Eğrisi — Görsel Benzerlik Tespiti")
    plt.xlabel("Yanlış Pozitif Oranı (FPR)")
    plt.ylabel("Doğru Pozitif Oranı (TPR)")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "roc_curve.png", dpi=150)
    plt.close()

    # 3) Karışıklık Matrisi (Confusion Matrix)
    plt.figure(figsize=(5.5, 4.5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Farklı Marka (0)", "Aynı Marka (1)"],
        yticklabels=["Farklı Marka (0)", "Aynı Marka (1)"],
    )
    plt.title(f"Karışıklık Matrisi (Eşik = {threshold:.2f})")
    plt.xlabel("Tahmin Edilen")
    plt.ylabel("Gerçek Etiket")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "confusion_matrix.png", dpi=150)
    plt.close()

    # 4) Benzerlik Dağılımı Histogramı
    plt.figure(figsize=(7.5, 4.5))
    pos_sims = test_sims[test_labels == 1]
    neg_sims = test_sims[test_labels == 0]
    plt.hist(neg_sims, bins=25, alpha=0.65, color="#e74c3c", label="Farklı Markalar (Negatif Çift)")
    plt.hist(pos_sims, bins=25, alpha=0.65, color="#2ecc71", label="Aynı Marka / Klon (Pozitif Çift)")
    plt.axvline(threshold, color="black", linestyle="--", lw=2, label=f"Optimal Eşik ({threshold:.2f})")
    plt.title("Kosinüs Görsel Benzerlik Dağılımı")
    plt.xlabel("Kosinüs Benzerliği")
    plt.ylabel("Örnek Sayısı")
    plt.legend()
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "similarity_distribution.png", dpi=150)
    plt.close()

    # 5) Embedding Uzayı 2B PCA Görselleştirmesi
    plt.figure(figsize=(8.5, 6))
    unique_brands = sorted(set(pca_labels))
    palette = sns.color_palette("tab20", len(unique_brands))
    for idx, b in enumerate(unique_brands):
        mask = [lbl == b for lbl in pca_labels]
        pts = pca_points[mask]
        plt.scatter(pts[:, 0], pts[:, 1], label=b, color=palette[idx], s=55, alpha=0.85, edgecolors="white")
    plt.title("Siamese CNN 128-Boyutlu Özellik Uzayı (2B PCA Projeksiyonu)")
    plt.xlabel("PCA Bileşen 1")
    plt.ylabel("PCA Bileşen 2")
    plt.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8)
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "embedding_pca.png", dpi=150)
    plt.close()


@torch.no_grad()
def build_brand_embedding_db(
    model: SiameseCNN, train_map: dict[str, list[Path]], device: torch.device
) -> tuple[dict, np.ndarray, list[str]]:
    """Her marka için ortalama L2-normalize referans embedding vektörü oluşturur."""
    model.eval()
    tf = get_inference_transform()
    brand_db: dict = {}
    all_vecs: list[np.ndarray] = []
    all_names: list[str] = []

    for brand_key, imgs in sorted(train_map.items()):
        vecs = []
        for p in imgs:
            img = Image.open(p).convert("RGB")
            t = tf(img).unsqueeze(0).to(device)
            v = model.forward_once(t).cpu().numpy()[0]
            vecs.append(v)
            all_vecs.append(v)
            all_names.append(BRAND_CONFIG.get(brand_key, {}).get("display_name", brand_key))

        mean_vec = np.mean(vecs, axis=0)
        mean_vec = mean_vec / (np.linalg.norm(mean_vec) + 1e-12)

        # Çoklu prototip (tam sayfa, tarayıcı çerçeveli, giriş bölgesi kırpması, karanlık mod vb.)
        # Her markadan en fazla 8 temsili L2-normalize vektör sakla
        step = max(1, len(vecs) // 8)
        prototypes = []
        for v in vecs[::step][:8]:
            nv = v / (np.linalg.norm(v) + 1e-12)
            prototypes.append(nv.tolist())
        prototypes.append(mean_vec.tolist())

        # Referans görsel olarak ham 1280x720 canlı ekran görüntüsünü seç
        raw_candidates = sorted((RAW_DIR / brand_key).glob("*.png")) if (RAW_DIR / brand_key).exists() else []
        ref_img_path = str(raw_candidates[0]) if raw_candidates else str(imgs[0])

        meta = BRAND_CONFIG.get(
            brand_key,
            {"display_name": brand_key.title(), "login_url": "", "official_domains": [f"{brand_key}.com"]},
        )
        brand_db[brand_key] = {
            "display_name": meta["display_name"],
            "login_url": meta["login_url"],
            "official_domains": meta["official_domains"],
            "reference_image": ref_img_path,
            "num_reference_samples": len(imgs),
            "embedding": mean_vec.tolist(),
            "prototypes": prototypes,
        }

    pca = PCA(n_components=2, random_state=42)
    pca_points = pca.fit_transform(np.asarray(all_vecs))
    return brand_db, pca_points, all_names


def train_model(epochs: int = 8, batch_size: int = 16, lr: float = 3e-4) -> dict:
    set_seed(42)
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Eğitim cihazı: {device}")

    brand_images, unknown_imgs = load_brand_images()
    train_map, test_map = split_train_test(brand_images, test_ratio=0.25, seed=42)

    train_pairs = build_pairs(train_map, unknown_imgs, pos_per_brand=24, seed=42)
    test_pairs = build_pairs(test_map, unknown_imgs, pos_per_brand=10, seed=99)

    print(
        f"[INFO] Marka sayısı: {len(brand_images)} | "
        f"Eğitim çiftleri: {len(train_pairs)} | Test çiftleri: {len(test_pairs)}"
    )

    train_ds = PairDataset(train_pairs, transform=get_train_transform())
    test_ds = PairDataset(test_pairs, transform=get_inference_transform())

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    model = SiameseCNN(embedding_dim=EMBEDDING_DIM, pretrained=True).to(device)
    criterion = CosineContrastiveLoss(margin=0.25)
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=1e-4
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    train_losses: list[float] = []
    val_losses: list[float] = []
    best_val_loss = float("inf")
    best_state = None

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        n_samples = 0

        for x1, x2, y in train_loader:
            x1, x2, y = x1.to(device), x2.to(device), y.to(device)
            optimizer.zero_grad()
            e1, e2 = model(x1, x2)
            loss = criterion(e1, e2, y)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * y.size(0)
            n_samples += y.size(0)

        scheduler.step()
        tr_loss = running_loss / max(1, n_samples)
        va_loss, _, _ = evaluate_pairs(model, test_loader, device, criterion)
        train_losses.append(tr_loss)
        val_losses.append(va_loss)

        print(f"  Epoch [{epoch:02d}/{epochs:02d}] | Train Loss: {tr_loss:.4f} | Test Loss: {va_loss:.4f}")

        if va_loss < best_val_loss:
            best_val_loss = va_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)

    # Nihai test değerlendirmesi
    final_loss, test_sims, test_labels = evaluate_pairs(model, test_loader, device, criterion)
    fpr, tpr, thresholds = roc_curve(test_labels, test_sims)
    roc_auc = float(auc(fpr, tpr))

    # Dengeli gerçek dünya eşiği: negatif %95 yüzdeliği ile pozitif %10 yüzdeliğinin orta noktası
    pos_sims = test_sims[test_labels == 1]
    neg_sims = test_sims[test_labels == 0]
    neg_p95 = float(np.percentile(neg_sims, 95))
    pos_p10 = float(np.percentile(pos_sims, 10))
    balanced_thr = 0.5 * (neg_p95 + pos_p10)
    optimal_threshold = float(np.clip(balanced_thr, 0.55, 0.72))

    preds = (test_sims >= optimal_threshold).astype(int)
    acc = float(accuracy_score(test_labels, preds))
    prec = float(precision_score(test_labels, preds, zero_division=0))
    rec = float(recall_score(test_labels, preds, zero_division=0))
    f1 = float(f1_score(test_labels, preds, zero_division=0))
    cm = confusion_matrix(test_labels, preds)

    # Model ağırlıklarını kaydet
    torch.save(
        {
            "embedding_dim": EMBEDDING_DIM,
            "model_state_dict": model.state_dict(),
            "optimal_threshold": optimal_threshold,
        },
        MODEL_PATH,
    )

    # Referans marka embedding veritabanını oluştur ve kaydet
    brand_db, pca_points, pca_labels = build_brand_embedding_db(model, train_map, device)
    with open(EMBEDDINGS_PATH, "w", encoding="utf-8") as f:
        json.dump(brand_db, f, ensure_ascii=False, indent=2)

    # Grafikleri üret
    save_plots(
        train_losses=train_losses,
        val_losses=val_losses,
        test_sims=test_sims,
        test_labels=test_labels,
        threshold=optimal_threshold,
        fpr=fpr,
        tpr=tpr,
        roc_auc=roc_auc,
        cm=cm,
        pca_points=pca_points,
        pca_labels=pca_labels,
    )

    metrics = {
        "backbone": "MobileNetV2 (Siamese CNN + Fine-Tuning)",
        "embedding_dim": EMBEDDING_DIM,
        "num_brands": len(brand_db),
        "brands": list(brand_db.keys()),
        "num_train_pairs": len(train_pairs),
        "num_test_pairs": len(test_pairs),
        "epochs": epochs,
        "final_test_loss": round(final_loss, 4),
        "optimal_threshold": round(optimal_threshold, 4),
        "accuracy": round(acc, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1_score": round(f1, 4),
        "roc_auc": round(roc_auc, 4),
        "mean_positive_similarity": round(float(test_sims[test_labels == 1].mean()), 4),
        "mean_negative_similarity": round(float(test_sims[test_labels == 0].mean()), 4),
        "confusion_matrix": cm.tolist(),
    }

    with open(METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)

    print("\n=== EĞİTİM VE DEĞERLENDİRME SONUÇLARI ===")
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    return metrics


if __name__ == "__main__":
    train_model(epochs=8, batch_size=16, lr=3e-4)
