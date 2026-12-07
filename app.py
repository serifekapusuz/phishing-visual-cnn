"""Görsel Benzerlik ile Sahte Giriş Sayfası (Phishing) Tespiti — Kişiselleştirilmiş Web Arayüzü."""

from __future__ import annotations

import html
import json
from pathlib import Path

import matplotlib.pyplot as plt
import streamlit as st
from PIL import Image

from src.capture import capture_url_screenshot
from src.config import DEMO_PHISHING_DIR, METRICS_PATH, PLOTS_DIR
from src.detector import DetectionResult, PhishingVisualDetector, create_visual_diff_image

st.set_page_config(
    page_title="PhishVision CNN — Görsel Phishing Tespiti",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)


CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;600&display=swap');

:root {
    --bg-main: #131722;
    --bg-card: rgba(26, 32, 46, 0.84);
    --border-subtle: rgba(203, 213, 225, 0.12);
    --accent-cyan: #7c9cf5;
    --accent-blue: #93a8f4;
    --accent-green: #6ec49c;
    --accent-red: #e57373;
    --accent-amber: #e6b972;
    --text-main: #e2e8f0;
    --text-muted: #9aa6b8;
}

/* Yumuşak arka plan */
.stApp {
    background-color: var(--bg-main);
    background-image:
        radial-gradient(circle at 14% 10%, rgba(124, 156, 245, 0.09), transparent 38%),
        radial-gradient(circle at 86% 14%, rgba(110, 196, 156, 0.06), transparent 36%);
    font-family: 'Inter', sans-serif;
    color: var(--text-main);
}

/* Varsayılan Streamlit üst/alt menülerini sadeleştir */
#MainMenu {visibility: hidden;}
footer {visibility: hidden;}
header[data-testid="stHeader"] {
    background: rgba(19, 23, 34, 0.65);
    backdrop-filter: blur(10px);
}

/* Özel Hero Kartı */
.hero-box {
    background: linear-gradient(135deg, rgba(26, 32, 46, 0.94) 0%, rgba(30, 38, 56, 0.88) 100%);
    border: 1px solid rgba(124, 156, 245, 0.22);
    border-radius: 18px;
    padding: 24px 28px;
    margin-bottom: 20px;
    box-shadow: 0 10px 28px rgba(0, 0, 0, 0.22);
}

.hero-top {
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 12px;
}

.hero-badge {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    background: rgba(124, 156, 245, 0.12);
    border: 1px solid rgba(124, 156, 245, 0.28);
    color: #b4c6fc;
    font-size: 0.78rem;
    font-weight: 600;
    letter-spacing: 0.04em;
    text-transform: uppercase;
    padding: 5px 12px;
    border-radius: 999px;
    margin-bottom: 10px;
}

.hero-title {
    font-size: 2.05rem;
    font-weight: 800;
    letter-spacing: -0.02em;
    margin: 0;
    background: linear-gradient(90deg, #e2e8f0 0%, #b4c6fc 60%, #99d5c9 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}

.hero-sub {
    color: var(--text-muted);
    font-size: 0.95rem;
    margin: 6px 0 0 0;
}

.hero-pills {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
}

.stat-pill {
    background: rgba(19, 23, 34, 0.65);
    border: 1px solid var(--border-subtle);
    border-radius: 10px;
    padding: 8px 14px;
    font-size: 0.82rem;
    color: #cbd5e1;
    display: flex;
    align-items: center;
    gap: 6px;
}

.stat-pill strong {
    color: #a5b4fc;
    font-family: 'JetBrains Mono', monospace;
}

/* Mimari akış şeridi */
.pipeline-bar {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 12px;
    margin-top: 18px;
    padding-top: 16px;
    border-top: 1px solid rgba(203, 213, 225, 0.1);
}

.pipe-step {
    background: rgba(19, 23, 34, 0.45);
    border: 1px solid rgba(203, 213, 225, 0.1);
    border-radius: 12px;
    padding: 10px 14px;
    display: flex;
    align-items: center;
    gap: 12px;
}

.pipe-num {
    width: 28px;
    height: 28px;
    border-radius: 8px;
    background: rgba(124, 156, 245, 0.22);
    border: 1px solid rgba(124, 156, 245, 0.35);
    color: #c7d2fe;
    font-weight: 700;
    font-size: 0.85rem;
    display: flex;
    align-items: center;
    justify-content: center;
    flex-shrink: 0;
}

.pipe-title {
    font-size: 0.85rem;
    font-weight: 600;
    color: #e2e8f0;
}

.pipe-desc {
    font-size: 0.76rem;
    color: var(--text-muted);
}

/* Karar (Verdict) Kartı */
.verdict-card {
    border-radius: 16px;
    padding: 20px 24px;
    margin: 14px 0 18px 0;
    backdrop-filter: blur(10px);
}

.verdict-phishing {
    background: linear-gradient(135deg, rgba(229, 115, 115, 0.16), rgba(26, 32, 46, 0.92));
    border: 1px solid rgba(229, 115, 115, 0.38);
    box-shadow: 0 8px 22px rgba(0, 0, 0, 0.2);
}

.verdict-safe {
    background: linear-gradient(135deg, rgba(110, 196, 156, 0.16), rgba(26, 32, 46, 0.92));
    border: 1px solid rgba(110, 196, 156, 0.38);
    box-shadow: 0 8px 22px rgba(0, 0, 0, 0.2);
}

.verdict-unknown {
    background: linear-gradient(135deg, rgba(230, 185, 114, 0.16), rgba(26, 32, 46, 0.92));
    border: 1px solid rgba(230, 185, 114, 0.36);
    box-shadow: 0 8px 22px rgba(0, 0, 0, 0.2);
}

.verdict-header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 10px;
    margin-bottom: 10px;
}

.verdict-title {
    font-size: 1.3rem;
    font-weight: 700;
    margin: 0;
    color: #f1f5f9;
}

.risk-chip {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.76rem;
    font-weight: 600;
    padding: 5px 12px;
    border-radius: 999px;
    text-transform: uppercase;
}

.risk-high { background: rgba(229, 115, 115, 0.18); color: #f5b5b5; border: 1px solid rgba(229, 115, 115, 0.38); }
.risk-low { background: rgba(110, 196, 156, 0.18); color: #a7e3c5; border: 1px solid rgba(110, 196, 156, 0.38); }
.risk-mid { background: rgba(230, 185, 114, 0.18); color: #f3d6a4; border: 1px solid rgba(230, 185, 114, 0.38); }

.verdict-desc {
    color: #cbd5e1;
    font-size: 0.93rem;
    line-height: 1.55;
    margin: 0 0 16px 0;
}

/* Özel KPI Grid */
.kpi-grid {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 12px;
}

.kpi-card {
    background: rgba(19, 23, 34, 0.52);
    border: 1px solid rgba(203, 213, 225, 0.1);
    border-radius: 12px;
    padding: 12px 16px;
}

.kpi-label {
    font-size: 0.74rem;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: var(--text-muted);
    margin-bottom: 4px;
}

.kpi-val {
    font-size: 1.12rem;
    font-weight: 600;
    color: #e2e8f0;
    font-family: 'JetBrains Mono', monospace;
    word-break: break-word;
}

/* Benzerlik ilerleme çubuğu */
.sim-bar-wrap {
    margin-top: 14px;
}

.sim-bar-track {
    width: 100%;
    height: 9px;
    background: rgba(203, 213, 225, 0.12);
    border-radius: 999px;
    overflow: hidden;
}

.sim-bar-fill {
    height: 100%;
    border-radius: 999px;
}

/* Sekme (Tab) çubuğu */
.stTabs [data-baseweb="tab-list"] {
    gap: 8px;
    background: rgba(26, 32, 46, 0.72);
    padding: 6px;
    border-radius: 14px;
    border: 1px solid var(--border-subtle);
}

.stTabs [data-baseweb="tab"] {
    border-radius: 10px !important;
    padding: 10px 18px !important;
    font-weight: 600 !important;
    color: #9aa6b8 !important;
    background: transparent !important;
    border: none !important;
}

.stTabs [aria-selected="true"] {
    background: rgba(124, 156, 245, 0.18) !important;
    color: #e2e8f0 !important;
    border: 1px solid rgba(124, 156, 245, 0.32) !important;
}

.stTabs [data-baseweb="tab-highlight"] {
    display: none;
}

/* Butonlar */
.stButton > button[kind="primary"] {
    background: linear-gradient(135deg, #6b8ce8 0%, #5c7cfa 100%) !important;
    color: #f8fafc !important;
    border: none !important;
    border-radius: 11px !important;
    padding: 0.6rem 1.4rem !important;
    font-weight: 600 !important;
    box-shadow: 0 4px 14px rgba(107, 140, 232, 0.22) !important;
    transition: all 0.18s ease !important;
}

.stButton > button[kind="primary"]:hover {
    transform: translateY(-1px);
    box-shadow: 0 6px 18px rgba(107, 140, 232, 0.32) !important;
}

.stButton > button[kind="secondary"] {
    background: rgba(26, 32, 46, 0.8) !important;
    color: #cbd5e1 !important;
    border: 1px solid rgba(203, 213, 225, 0.16) !important;
    border-radius: 10px !important;
    font-weight: 500 !important;
    transition: all 0.18s ease !important;
}

.stButton > button[kind="secondary"]:hover {
    border-color: rgba(124, 156, 245, 0.45) !important;
    color: #e2e8f0 !important;
    background: rgba(124, 156, 245, 0.1) !important;
}

/* Input ve Select kutuları */
.stTextInput input, .stSelectbox div[data-baseweb="select"] > div {
    background-color: rgba(22, 28, 41, 0.9) !important;
    border: 1px solid rgba(203, 213, 225, 0.16) !important;
    border-radius: 10px !important;
    color: #e2e8f0 !important;
}

/* Görsel çerçeveleri */
[data-testid="stImage"] img {
    border-radius: 14px;
    border: 1px solid rgba(203, 213, 225, 0.14);
    box-shadow: 0 8px 22px rgba(0, 0, 0, 0.22);
}

.img-card-label {
    font-size: 0.8rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    color: #b4c6fc;
    margin-bottom: 6px;
}

/* Yan panel (Sidebar) */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #171c29 0%, #131722 100%) !important;
    border-right: 1px solid rgba(203, 213, 225, 0.1);
}

.brand-chip-wrap {
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
    margin-top: 8px;
}

.brand-chip {
    background: rgba(26, 32, 46, 0.85);
    border: 1px solid rgba(124, 156, 245, 0.2);
    color: #cbd5e1;
    font-size: 0.76rem;
    font-weight: 500;
    padding: 4px 10px;
    border-radius: 8px;
}

/* Metrik kartları (Tab 4 için) */
[data-testid="stMetric"] {
    background: var(--bg-card);
    border: 1px solid var(--border-subtle);
    border-radius: 14px;
    padding: 14px 16px;
}

/* Özel alt bilgi */
.custom-footer {
    margin-top: 32px;
    padding-top: 14px;
    border-top: 1px solid rgba(148, 163, 184, 0.14);
    display: flex;
    justify-content: space-between;
    color: var(--text-muted);
    font-size: 0.8rem;
}

@media (max-width: 900px) {
    .pipeline-bar, .kpi-grid {
        grid-template-columns: 1fr;
    }
}
</style>
"""


@st.cache_resource
def load_detector() -> PhishingVisualDetector:
    return PhishingVisualDetector()


def load_metrics() -> dict:
    if METRICS_PATH.exists():
        with open(METRICS_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


def render_hero(metrics: dict, num_brands: int) -> None:
    acc = f"%{metrics.get('accuracy', 0) * 100:.1f}" if metrics else "-"
    auc_val = f"{metrics.get('roc_auc', 0):.4f}" if metrics else "-"
    st.markdown(
        f"""
        <div class="hero-box">
            <div class="hero-top">
                <div>
                    <div class="hero-badge">🛡️ Ağ ve Bilgi Güvenliği • Canlı Analiz Paneli</div>
                    <h1 class="hero-title">PhishVision CNN</h1>
                    <p class="hero-sub">
                        Görsel Benzerlik Tabanlı Sahte Giriş Sayfası (Phishing) Tespit Sistemi
                    </p>
                </div>
                <div class="hero-pills">
                    <div class="stat-pill">Model: <strong>Siamese CNN</strong></div>
                    <div class="stat-pill">Korunan Marka: <strong>{num_brands}</strong></div>
                    <div class="stat-pill">Doğruluk: <strong>{acc}</strong></div>
                    <div class="stat-pill">ROC-AUC: <strong>{auc_val}</strong></div>
                </div>
            </div>
            <div class="pipeline-bar">
                <div class="pipe-step">
                    <div class="pipe-num">1</div>
                    <div>
                        <div class="pipe-title">Ekran Görüntüsü Yakalama</div>
                        <div class="pipe-desc">Playwright ile canlı sayfa görüntüsü veya dosya yükleme</div>
                    </div>
                </div>
                <div class="pipe-step">
                    <div class="pipe-num">2</div>
                    <div>
                        <div class="pipe-title">Siamese CNN Vektörleme</div>
                        <div class="pipe-desc">MobileNetV2 Fine-Tune ile 128-boyutlu görsel embedding</div>
                    </div>
                </div>
                <div class="pipe-step">
                    <div class="pipe-num">3</div>
                    <div>
                        <div class="pipe-title">Benzerlik + Domain Kararı</div>
                        <div class="pipe-desc">Kosinüs benzerliği ve resmi alan adı çapraz doğrulaması</div>
                    </div>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_detection_result(img: Image.Image, result: DetectionResult) -> None:
    """Tespit sonucunu özel HTML karar kartı, görsel karşılaştırma ve koyu temalı grafik ile gösterir."""
    if result.verdict == "PHISHING":
        card_cls = "verdict-phishing"
        icon = "🚨"
        chip_cls = "risk-high"
        bar_grad = "linear-gradient(90deg, #e57373, #e69a72)"
    elif result.verdict == "SAFE":
        card_cls = "verdict-safe"
        icon = "✅"
        chip_cls = "risk-low"
        bar_grad = "linear-gradient(90deg, #6ec49c, #7c9cf5)"
    else:
        card_cls = "verdict-unknown"
        icon = "⚠️"
        chip_cls = "risk-mid"
        bar_grad = "linear-gradient(90deg, #e6b972, #d4a373)"

    sim_pct = max(0.0, min(100.0, result.similarity * 100.0))
    domain_status = "Resmi ✅" if result.domain_matches else "Uyuşmuyor ❌"
    safe_brand = html.escape(result.matched_brand_name)
    safe_domain = html.escape(result.extracted_domain or "-")
    safe_verdict = html.escape(result.verdict_tr)
    safe_risk = html.escape(result.risk_level)
    plain_explanation = html.escape(result.explanation.replace("**", "").replace("`", ""))

    st.markdown(
        f"""
        <div class="verdict-card {card_cls}">
            <div class="verdict-header">
                <h3 class="verdict-title">{icon} {safe_verdict}</h3>
                <span class="risk-chip {chip_cls}">RİSK: {safe_risk}</span>
            </div>
            <p class="verdict-desc">{plain_explanation}</p>
            <div class="kpi-grid">
                <div class="kpi-card">
                    <div class="kpi-label">En Benzer Marka</div>
                    <div class="kpi-val">{safe_brand}</div>
                </div>
                <div class="kpi-card">
                    <div class="kpi-label">Görsel Benzerlik</div>
                    <div class="kpi-val">%{sim_pct:.1f}</div>
                </div>
                <div class="kpi-card">
                    <div class="kpi-label">Tespit Edilen Domain</div>
                    <div class="kpi-val">{safe_domain}</div>
                </div>
                <div class="kpi-card">
                    <div class="kpi-label">Domain Doğrulama</div>
                    <div class="kpi-val">{domain_status}</div>
                </div>
            </div>
            <div class="sim-bar-wrap">
                <div class="sim-bar-track">
                    <div class="sim-bar-fill" style="width: {sim_pct:.1f}%; background: {bar_grad};"></div>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Görsel Karşılaştırma
    st.markdown("#### 🔍 Görsel Karşılaştırma ve Fark Analizi")
    ref_img = None
    if result.reference_image_path and Path(result.reference_image_path).exists():
        ref_img = Image.open(result.reference_image_path).convert("RGB")

    if ref_img is not None:
        col_a, col_b, col_c = st.columns(3)
        with col_a:
            st.markdown('<div class="img-card-label">01 • İncelenen Sayfa</div>', unsafe_allow_html=True)
            st.image(img, caption=result.submitted_url, use_container_width=True)
        with col_b:
            st.markdown(
                f'<div class="img-card-label">02 • Resmi Referans ({safe_brand})</div>',
                unsafe_allow_html=True,
            )
            st.image(ref_img, caption=f"Resmi: {', '.join(result.official_domains)}", use_container_width=True)
        with col_c:
            st.markdown('<div class="img-card-label">03 • Piksel Fark Isı Haritası</div>', unsafe_allow_html=True)
            diff_img = create_visual_diff_image(img, ref_img)
            st.image(diff_img, caption="Kırmızı bölgeler piksel farkını gösterir", use_container_width=True)
    else:
        st.image(img, caption=result.submitted_url, use_container_width=True)

    # Koyu temaya uyumlu Kosinüs Benzerliği Grafiği
    st.markdown("#### 📈 En Yakın 5 Marka Benzerlik Skoru (Kosinüs Benzerliği)")
    names = [m["display_name"] for m in result.top_matches][::-1]
    sims = [m["similarity"] * 100 for m in result.top_matches][::-1]
    colors = [
        "#e57373" if (m["similarity"] >= result.threshold and result.verdict == "PHISHING")
        else "#6ec49c" if (m["similarity"] >= result.threshold and result.verdict == "SAFE")
        else "#7c9cf5"
        for m in result.top_matches
    ][::-1]

    fig, ax = plt.subplots(figsize=(8.0, 3.1))
    fig.patch.set_facecolor("#181e2c")
    ax.set_facecolor("#181e2c")

    bars = ax.barh(names, sims, color=colors, height=0.58, edgecolor="none")
    ax.axvline(
        result.threshold * 100,
        color="#e6b972",
        linestyle="--",
        linewidth=1.6,
        label=f"Karar Eşiği (%{result.threshold * 100:.1f})",
    )
    ax.set_xlim(0, 108)
    ax.set_xlabel("Görsel Benzerlik (%)", color="#cbd5e1", fontsize=9)
    ax.tick_params(colors="#e2e8f0", labelsize=9)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("bottom", "left"):
        ax.spines[spine].set_color("#334155")
    ax.grid(axis="x", color="#1e293b", linestyle="--", linewidth=0.8)
    ax.set_axisbelow(True)
    legend = ax.legend(loc="lower right", facecolor="#1e293b", edgecolor="#334155", labelcolor="#f8fafc")
    legend.get_frame().set_alpha(0.9)

    for bar, val in zip(bars, sims):
        ax.text(
            min(val + 1.8, 101),
            bar.get_y() + bar.get_height() / 2,
            f"%{val:.1f}",
            va="center",
            color="#f8fafc",
            fontweight="bold",
            fontsize=9,
        )

    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


def main() -> None:
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

    try:
        detector = load_detector()
    except FileNotFoundError as exc:
        st.error(str(exc))
        st.info("Önce veri toplayıp modeli eğitin:\n`python -m src.capture` ve `python -m src.train`")
        return

    metrics = load_metrics()
    render_hero(metrics, len(detector.brand_db))

    # Yan Panel
    with st.sidebar:
        st.markdown(
            """
            <div style="padding: 8px 0 12px 0;">
                <div style="font-size: 1.15rem; font-weight: 700; color: #b4c6fc;">⚙️ Kontrol Paneli</div>
                <div style="font-size: 0.8rem; color: #94a3b8;">Tespit hassasiyetini canlı ayarlayın</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        threshold = st.slider(
            "Görsel Benzerlik Eşiği",
            min_value=0.30,
            max_value=0.95,
            value=float(round(detector.threshold, 2)),
            step=0.01,
            help="Bu eşiğin üzerinde bir markaya benzeyen ancak resmi alan adına sahip olmayan sayfalar PHISHING olarak işaretlenir.",
        )

        st.divider()
        st.markdown("##### 🧠 Model Özeti")
        st.markdown(
            f"""
            <div style="font-size: 0.84rem; color: #cbd5e1; line-height: 1.8;">
                <div><strong>Mimari:</strong> {html.escape(str(metrics.get('backbone', 'Siamese CNN')))}</div>
                <div><strong>Vektör Boyutu:</strong> <code>{metrics.get('embedding_dim', 128)}-D</code></div>
                <div><strong>F1 Skoru:</strong> <code>%{metrics.get('f1_score', 0) * 100:.1f}</code></div>
                <div><strong>ROC-AUC:</strong> <code>{metrics.get('roc_auc', 0):.4f}</code></div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.divider()
        st.markdown("##### 🏢 Korunan Markalar")
        chips_html = "".join(
            f'<span class="brand-chip">{html.escape(info["display_name"])}</span>'
            for info in detector.brand_db.values()
        )
        st.markdown(f'<div class="brand-chip-wrap">{chips_html}</div>', unsafe_allow_html=True)

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "🌐 Canlı URL Tara",
            "🎭 Phishing Simülatörü",
            "🖼️ Ekran Görüntüsü Yükle",
            "📊 Model Performansı",
        ]
    )

    # TAB 1: CANLI URL TARAMA
    with tab1:
        st.markdown("### Canlı Web Sayfası Analizi")
        st.caption(
            "Bir URL girin veya hızlı test butonlarını kullanın. Sistem Playwright ile canlı ekran görüntüsü alır ve Siamese CNN ile analiz eder."
        )

        preset_col1, preset_col2, preset_col3, preset_col4 = st.columns(4)
        if "live_url" not in st.session_state:
            st.session_state["live_url"] = "https://github.com/login"

        if preset_col1.button("GitHub (Resmi)", use_container_width=True):
            st.session_state["live_url"] = "https://github.com/login"
        if preset_col2.button("e-Devlet (Resmi)", use_container_width=True):
            st.session_state["live_url"] = "https://giris.turkiye.gov.tr/Giris/"
        if preset_col3.button("Wikipedia (Resmi)", use_container_width=True):
            st.session_state["live_url"] = "https://en.wikipedia.org/w/index.php?title=Special:UserLogin"
        if preset_col4.button("Netflix (Resmi)", use_container_width=True):
            st.session_state["live_url"] = "https://www.netflix.com/login"

        url_input = st.text_input("Taranacak Hedef URL", key="live_url", placeholder="https://...")
        if st.button("🚀 Canlı Ekran Görüntüsü Al ve Analiz Et", type="primary"):
            if not url_input.strip():
                st.warning("Lütfen geçerli bir URL girin.")
            else:
                with st.spinner("Canlı sayfanın ekran görüntüsü alınıyor ve Siamese CNN ile analiz ediliyor..."):
                    try:
                        img = capture_url_screenshot(url_input.strip())
                        res = detector.detect(img, url_input.strip(), threshold_override=threshold)
                        render_detection_result(img, res)
                    except Exception as exc:
                        st.error(f"URL taranırken hata oluştu: {exc}")

    # TAB 2: PHISHING SALDIRI SİMÜLATÖRÜ
    with tab2:
        st.markdown("### Sahte Giriş Sayfası (Phishing) Saldırı Simülatörü")
        st.caption(
            "Saldırganların gerçek bir giriş ekranını kopyalayıp sahte bir alan adında yayınlamasını canlı simüle edin."
        )

        demo_files = sorted(DEMO_PHISHING_DIR.glob("fake_*.png")) if DEMO_PHISHING_DIR.exists() else []
        if not demo_files:
            st.info("Demo sahte sayfa görselleri bulunamadı.")
        else:
            brand_keys = [
                f.stem.replace("fake_", "")
                for f in demo_files
                if f.stem.replace("fake_", "") in detector.brand_db
            ]
            c_left, c_right = st.columns([1, 1])
            with c_left:
                selected_brand = st.selectbox(
                    "Taklit Edilen Marka",
                    options=brand_keys,
                    format_func=lambda k: detector.brand_db[k]["display_name"],
                )
            with c_right:
                scenario = st.radio(
                    "Test Senaryosu",
                    options=["Sahte Alan Adı (Phishing Saldırısı)", "Resmi Alan Adı (Meşru Kullanım)"],
                    horizontal=True,
                )

            default_fake_url = f"https://{selected_brand}-hesap-dogrulama-guvenlik.xyz/login"
            if scenario.startswith("Sahte"):
                sim_url = st.text_input("Saldırganın Sahte URL'si", value=default_fake_url)
            else:
                official_url = detector.brand_db[selected_brand]["login_url"]
                sim_url = st.text_input("Resmi URL", value=official_url)

            if st.button("🧪 Simülasyonu Başlat", type="primary"):
                demo_img_path = DEMO_PHISHING_DIR / f"fake_{selected_brand}.png"
                demo_img = Image.open(demo_img_path).convert("RGB")
                res = detector.detect(demo_img, sim_url, threshold_override=threshold)
                render_detection_result(demo_img, res)

    # TAB 3: EKRAN GÖRÜNTÜSÜ YÜKLE
    with tab3:
        st.markdown("### Ekran Görüntüsü Yükleyerek Analiz Et")
        st.caption(
            "Ekran görüntüsünü yükleyin ve sayfanın açıldığı gerçek URL'yi yazın "
            "(örn. resmi sayfa için https://www.instagram.com/accounts/login/, sahte sayfa testi için farklı bir alan adı)."
        )
        uploaded = st.file_uploader("Sayfa Ekran Görüntüsü (PNG / JPG)", type=["png", "jpg", "jpeg"])
        claimed_url = st.text_input(
            "Sayfanın Açıldığı URL (Domain Doğrulaması İçin)",
            value="",
            placeholder="Örn: https://www.instagram.com/accounts/login/",
        )
        if uploaded is not None:
            img = Image.open(uploaded).convert("RGB")
            if st.button("🔎 Yüklenen Görseli Analiz Et", type="primary"):
                res = detector.detect(img, claimed_url, threshold_override=threshold)
                render_detection_result(img, res)

    # TAB 4: MODEL PERFORMANSI VE GRAFİKLER
    with tab4:
        st.markdown("### Siamese CNN Eğitim ve Değerlendirme Metrikleri")
        if metrics:
            m1, m2, m3, m4, m5 = st.columns(5)
            m1.metric("Accuracy", f"%{metrics['accuracy'] * 100:.1f}")
            m2.metric("Precision", f"%{metrics['precision'] * 100:.1f}")
            m3.metric("Recall", f"%{metrics['recall'] * 100:.1f}")
            m4.metric("F1 Score", f"%{metrics['f1_score'] * 100:.1f}")
            m5.metric("ROC-AUC", f"{metrics['roc_auc']:.4f}")

            st.caption(
                f"Pozitif Çift Ortalama Benzerlik: {metrics['mean_positive_similarity']:.3f} • "
                f"Negatif Çift Ortalama Benzerlik: {metrics['mean_negative_similarity']:.3f} • "
                f"Optimal Eşik: {metrics['optimal_threshold']:.3f}"
            )

        plot_specs = [
            ("training_loss.png", "Eğitim ve Test Kayıp Eğrisi"),
            ("roc_curve.png", "ROC Eğrisi ve AUC Skoru"),
            ("confusion_matrix.png", "Karışıklık Matrisi"),
            ("similarity_distribution.png", "Pozitif vs. Negatif Kosinüs Benzerlik Dağılımı"),
            ("embedding_pca.png", "128-Boyutlu CNN Özellik Uzayı (2B PCA)"),
        ]

        cols = st.columns(2)
        idx = 0
        for filename, title in plot_specs:
            p = PLOTS_DIR / filename
            if p.exists():
                with cols[idx % 2]:
                    st.markdown(f'<div class="img-card-label">{title}</div>', unsafe_allow_html=True)
                    st.image(str(p), use_container_width=True)
                idx += 1

    st.markdown(
        """
        <div class="custom-footer">
            <span>🛡️ PhishVision CNN • Görsel Benzerlik ile Sahte Giriş Sayfası Tespiti</span>
            <span>Ağ ve Bilgi Güvenliği Projesi</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
