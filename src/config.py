from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
DATASET_DIR = DATA_DIR / "dataset"
UNKNOWN_DIR = DATA_DIR / "unknown"
DEMO_PHISHING_DIR = DATA_DIR / "demo_phishing"
ARTIFACTS_DIR = BASE_DIR / "artifacts"
PLOTS_DIR = ARTIFACTS_DIR / "plots"

MODEL_PATH = ARTIFACTS_DIR / "siamese_cnn.pt"
EMBEDDINGS_PATH = ARTIFACTS_DIR / "brand_embeddings.json"
METRICS_PATH = ARTIFACTS_DIR / "metrics.json"

IMAGE_SIZE = 224
EMBEDDING_DIM = 128
DEFAULT_SIMILARITY_THRESHOLD = 0.78

# Bilinen markalar: canlı giriş sayfası URL'si ve resmi domain listesi
BRAND_CONFIG = {
    "github": {
        "display_name": "GitHub",
        "login_url": "https://github.com/login",
        "official_domains": ["github.com"],
    },
    "google": {
        "display_name": "Google",
        "login_url": "https://accounts.google.com/",
        "official_domains": ["google.com", "accounts.google.com"],
    },
    "microsoft": {
        "display_name": "Microsoft",
        "login_url": "https://login.live.com/",
        "official_domains": ["live.com", "microsoft.com", "microsoftonline.com"],
    },
    "facebook": {
        "display_name": "Facebook",
        "login_url": "https://www.facebook.com/login/",
        "official_domains": ["facebook.com", "fb.com"],
    },
    "instagram": {
        "display_name": "Instagram",
        "login_url": "https://www.instagram.com/accounts/login/",
        "official_domains": ["instagram.com"],
    },
    "netflix": {
        "display_name": "Netflix",
        "login_url": "https://www.netflix.com/login",
        "official_domains": ["netflix.com"],
    },
    "linkedin": {
        "display_name": "LinkedIn",
        "login_url": "https://www.linkedin.com/login",
        "official_domains": ["linkedin.com"],
    },
    "spotify": {
        "display_name": "Spotify",
        "login_url": "https://accounts.spotify.com/en/login",
        "official_domains": ["spotify.com"],
    },
    "wikipedia": {
        "display_name": "Wikipedia",
        "login_url": "https://en.wikipedia.org/w/index.php?title=Special:UserLogin",
        "official_domains": ["wikipedia.org"],
    },
    "steam": {
        "display_name": "Steam",
        "login_url": "https://store.steampowered.com/login/",
        "official_domains": ["steampowered.com", "steamcommunity.com"],
    },
    "edevlet": {
        "display_name": "e-Devlet Kapısı",
        "login_url": "https://giris.turkiye.gov.tr/Giris/",
        "official_domains": ["turkiye.gov.tr"],
    },
    "dropbox": {
        "display_name": "Dropbox",
        "login_url": "https://www.dropbox.com/login",
        "official_domains": ["dropbox.com"],
    },
}

# Negatif (bilinmeyen / giriş sayfası olmayan) kontrol siteleri
UNKNOWN_URLS = {
    "example": "https://example.com/",
    "python_org": "https://www.python.org/",
    "hackernews": "https://news.ycombinator.com/",
    "w3c": "https://www.w3.org/",
}

# Canlı ekran görüntüsü alırken kullanılacak farklı ekran çözünürlükleri
VIEWPORTS = [
    {"width": 1280, "height": 720},
    {"width": 1366, "height": 768},
    {"width": 1440, "height": 900},
    {"width": 1024, "height": 768},
]
