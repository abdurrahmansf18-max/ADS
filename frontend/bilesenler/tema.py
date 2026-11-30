"""
Arayüz — tema: projeksiyon uyumlu açık tema tokenları, durum simgeleri ve CSS stili.

Renkler videodaki çizimlerle aynı anlamı taşır: yeşil başarılı, kehribar uyarı, kırmızı hata ya da risk,
gri kilitli. Renk hiçbir yerde tek başına bilgi taşımaz; yanında her zaman simge ve yazı vardır.
Tüm metin ve etkileşimli sınır çiftleri projeksiyonda ve aydınlık sınıflarda net okunacak biçimde
WCAG 2.1 AA+ kontrast ölçütlerine göre tek token tablosundan (COLORS -> :root CSS değişkenleri) yönetilir.
Soru işareti (?) ipucu simgeleri arayüzü sade tutmak için gizlenmiştir.
"""

import streamlit as st

COLORS = {
    "background": "#F4F6FA",      # yumuşak açık zemin (projeksiyonda göz yormaz)
    "panel": "#F8FAFC",           # metrik kartları ve iç paneller
    "card": "#FFFFFF",            # ana işlem kartı (yüksek okunurluk)
    "sidebar": "#EBEEF5",         # yan menü (net katman ayrımı)
    "terminal": "#F1F5F9",        # açık terminal çıktı kutusu
    "accent": "#1D4ED8",          # otoyol laciverti (ana vurgu, WCAG AA >= 6.1:1)
    "accent_hover": "#1E40AF",    # ana vurgu üzerine gelince
    "on_accent": "#FFFFFF",       # ana vurgu üzerindeki yazı
    "success": "#15803D",         # başarılı / şerit alanı
    "warning": "#B45309",         # uyarı / sarı risk
    "error": "#C81E1E",           # hata / kırmızı risk
    "muted": "#475569",           # ikincil yazı / kilitli / bekliyor
    "text": "#0F172A",            # ana metin
    "text_strong": "#0B1220",     # güçlü başlık metni
    "border": "#CBD5E1",          # yüzey ayırıcı çizgi
    "border_strong": "#64748B",   # etkileşimli/hover sınırı (WCAG 1.4.11 >= 4.4:1)
    "group": "#1E40AF",           # liste ve şerit grup başlıkları
}

# Durum -> (simge, yazı, st.badge rengi)
STATES = {
    "done": ("✓", "Bitti", "green"),
    "ready": ("▶", "Çalıştırılabilir", "primary"),
    "next": ("●", "Sırada", "primary"),
    "running": ("●", "Çalışıyor", "orange"),
    "locked": ("🔒", "Kilitli", "gray"),
    "redo": ("↻", "Yeniden yapılmalı", "orange"),
    "success": ("✓", "Başarılı", "green"),
    "warning": ("!", "Uyarı", "orange"),
    "error": ("✗", "Hata", "red"),
    "stopped": ("■", "Durduruldu", "gray"),
}

_CSS = f"""
<style>
:root {{
    --ads-bg: {COLORS['background']};
    --ads-panel: {COLORS['panel']};
    --ads-card: {COLORS['card']};
    --ads-sidebar: {COLORS['sidebar']};
    --ads-terminal: {COLORS['terminal']};
    --ads-accent: {COLORS['accent']};
    --ads-accent-hover: {COLORS['accent_hover']};
    --ads-on-accent: {COLORS['on_accent']};
    --ads-success: {COLORS['success']};
    --ads-warning: {COLORS['warning']};
    --ads-error: {COLORS['error']};
    --ads-muted: {COLORS['muted']};
    --ads-text: {COLORS['text']};
    --ads-text-strong: {COLORS['text_strong']};
    --ads-border: {COLORS['border']};
    --ads-border-strong: {COLORS['border_strong']};
    --ads-group: {COLORS['group']};
    --ads-radius-sm: 8px;
    --ads-radius-md: 10px;
    --ads-radius-lg: 14px;
    --ads-shadow-card: 0 6px 22px rgba(15, 23, 42, 0.06), 0 1px 3px rgba(15, 23, 42, 0.05);
    --ads-shadow-metric: 0 2px 6px rgba(15, 23, 42, 0.04);
    --ads-ease: 150ms ease;
}}

/* Zemin: projeksiyonda parlamayan temiz açık zemin ve çok hafif üst derinlik. */
[data-testid="stAppViewContainer"] {{
    background:
        radial-gradient(1100px 460px at 8% -12%, rgba(29, 78, 216, 0.05), transparent 60%),
        radial-gradient(900px 500px at 100% -8%, rgba(21, 128, 61, 0.035), transparent 55%),
        var(--ads-bg);
}}
[data-testid="stHeader"] {{ background: transparent; }}

/* Ana içerik alanı: geniş ekran ve projeksiyonda dengeli okuma genişliği. */
[data-testid="stMainBlockContainer"] {{
    max-width: 1380px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}}

/* Yan menü: açık gri-mavi yüzey, net sağ sınır ve sabit açma/kapama kontrolleri. */
[data-testid="stSidebar"] {{
    background: var(--ads-sidebar);
    border-right: 1px solid var(--ads-border);
}}
[data-testid="stSidebarHeader"] {{
    position: sticky;
    top: 0;
    z-index: 5;
    background: var(--ads-sidebar);
}}
[data-testid="stExpandSidebarButton"] {{
    position: fixed;
    top: 0.75rem;
    left: 0.75rem;
    z-index: 1000;
}}
[data-testid="stSidebarNav"] a {{
    border-radius: var(--ads-radius-sm);
    padding-top: 0.45rem;
    padding-bottom: 0.45rem;
    transition: background var(--ads-ease), border-color var(--ads-ease);
}}
[data-testid="stSidebarNav"] a[aria-current="page"] {{
    background: rgba(29, 78, 216, 0.11);
    border-left: 3px solid var(--ads-accent);
    font-weight: 700;
}}
[data-testid="stSidebar"] p {{
    font-variant-numeric: tabular-nums;
}}

/* İşlem kartı: saf beyaz yüzey, yumuşak gölge ve net kenarlık. */
[class*="st-key-ads_kart"] {{
    background: var(--ads-card);
    border-color: var(--ads-border) !important;
    border-radius: var(--ads-radius-lg) !important;
    padding: 1.2rem 1.4rem 1.35rem 1.4rem !important;
    box-shadow: var(--ads-shadow-card);
}}

/* Kilit kutusu: eksik önkoşulu tek bakışta ayırt eden kehribar sol şerit. */
[class*="st-key-ads_kilit_"] {{
    background: rgba(180, 83, 9, 0.06);
    border-color: var(--ads-border) !important;
    border-left: 3px solid var(--ads-warning) !important;
    border-radius: var(--ads-radius-md) !important;
}}
.ads-lock {{
    color: var(--ads-muted);
    font-size: 0.9rem;
    line-height: 1.45;
}}

/* Metrik kartları: sabit rakam genişliği (tabular-nums) ile canlı çalışırken titreşimsiz sayılar. */
[data-testid="stMetric"] {{
    background: var(--ads-panel);
    border-color: var(--ads-border) !important;
    border-radius: var(--ads-radius-md) !important;
    padding: 0.85rem 1rem !important;
    box-shadow: var(--ads-shadow-metric);
    transition: border-color var(--ads-ease);
}}
[data-testid="stMetric"]:hover {{
    border-color: var(--ads-border-strong) !important;
}}
[data-testid="stMetricLabel"] p {{
    color: var(--ads-muted);
    font-size: 0.82rem;
    font-weight: 600;
    letter-spacing: 0.01em;
}}
[data-testid="stMetricValue"] {{
    font-variant-numeric: tabular-nums;
    font-weight: 700;
    color: var(--ads-text-strong);
}}

/* Düğmeler ve açılır kutular: tutarlı köşe yarıçapı, net hover sınırı ve WCAG 2.4.7 odak halkası. */
button[data-testid="stBaseButton-primary"] {{
    color: var(--ads-on-accent) !important;
    font-weight: 700 !important;
    border-radius: var(--ads-radius-sm) !important;
    transition: background var(--ads-ease), box-shadow var(--ads-ease), transform var(--ads-ease);
}}
button[data-testid="stBaseButton-primary"] p {{
    color: var(--ads-on-accent) !important;
}}
button[data-testid="stBaseButton-primary"]:hover:not(:disabled) {{
    background: var(--ads-accent-hover) !important;
    box-shadow: 0 4px 14px rgba(29, 78, 216, 0.24);
}}
button[data-testid="stBaseButton-secondary"] {{
    background: var(--ads-card) !important;
    color: var(--ads-text) !important;
    border-color: var(--ads-border) !important;
    border-radius: var(--ads-radius-sm) !important;
    transition: border-color var(--ads-ease), background var(--ads-ease);
}}
button[data-testid="stBaseButton-secondary"]:hover:not(:disabled) {{
    border-color: var(--ads-border-strong) !important;
    background: var(--ads-panel) !important;
}}
button:focus-visible,
[role="button"]:focus-visible,
[data-testid="stExpander"] summary:focus-visible,
input:focus-visible,
select:focus-visible,
textarea:focus-visible {{
    outline: 2px solid var(--ads-accent) !important;
    outline-offset: 2px !important;
}}

/* Sol adım şeridi (Kurulum) ve 24 işlem menüsü (Tek işlem): sola hizalı, kolay taranan liste düğmeleri. */
[class*="st-key-ku_adim_"] button,
[class*="st-key-ti_sec_"] button {{
    justify-content: flex-start !important;
    text-align: left !important;
    padding: 0.48rem 0.78rem !important;
    font-variant-numeric: tabular-nums;
}}
[class*="st-key-ku_adim_"] button p,
[class*="st-key-ti_sec_"] button p {{
    text-align: left;
    line-height: 1.3;
}}

/* Açılır kutular, açılır pencereler ve medya çerçeveleri. */
[data-testid="stExpander"] {{
    border-color: var(--ads-border) !important;
    border-radius: var(--ads-radius-md) !important;
    background: var(--ads-panel);
    transition: border-color var(--ads-ease);
}}
[data-testid="stExpander"]:hover {{
    border-color: var(--ads-border-strong) !important;
}}
[data-testid="stPopoverBody"] {{
    border: 1px solid var(--ads-border-strong) !important;
    border-radius: var(--ads-radius-md) !important;
    box-shadow: 0 10px 26px rgba(15, 23, 42, 0.14);
}}
[data-testid="stVideo"],
[data-testid="stImage"] img {{
    border-radius: var(--ads-radius-md);
    border: 1px solid var(--ads-border);
}}
[data-testid="stDataFrame"] {{
    border-radius: var(--ads-radius-md);
    overflow: hidden;
}}

/* Terminal kutusu: projeksiyonda net okunan açık arduvaz zemin ve koyu monospace yazı. */
.ads-terminal {{
    background: var(--ads-terminal);
    border: 1px solid var(--ads-border);
    border-radius: var(--ads-radius-md);
    padding: 12px 14px;
    overflow: auto;
    display: flex;
    flex-direction: column-reverse;
    scrollbar-color: var(--ads-border-strong) var(--ads-terminal);
    scrollbar-width: thin;
}}
.ads-terminal pre {{
    margin: 0;
    white-space: pre-wrap;
    word-break: break-word;
    font-family: ui-monospace, "JetBrains Mono", "Fira Code", Menlo, Consolas, monospace;
    font-size: 0.82rem;
    line-height: 1.45;
    color: var(--ads-text);
    background: transparent;
}}
.ads-terminal .ads-cmd {{ color: var(--ads-accent); font-weight: 600; }}
.ads-terminal .ads-error {{ color: var(--ads-error); font-weight: 600; }}
.ads-terminal .ads-warning {{ color: var(--ads-warning); font-weight: 600; }}

/* Başlık hiyerarşisi: sayfa (lacivert), kart (koyu + lacivert no), numaralı bölüm, grup (koyu mavi). */
.ads-baslik {{
    color: var(--ads-accent);
    font-size: 2.05rem;
    font-weight: 800;
    line-height: 1.18;
    letter-spacing: -0.02em;
}}
.ads-kart-baslik {{
    color: var(--ads-text-strong);
    font-size: 1.28rem;
    font-weight: 700;
    letter-spacing: -0.01em;
}}
.ads-kart-baslik .ads-no {{
    color: var(--ads-accent);
    margin-right: 0.35rem;
    font-variant-numeric: tabular-nums;
}}
[class*="st-key-ads_bolum_"] {{
    margin-top: 1.2rem;
    margin-bottom: 0.25rem;
    padding-bottom: 0.42rem;
    border-bottom: 1px solid var(--ads-border);
}}
.ads-bolum {{
    display: inline-flex;
    align-items: center;
    color: var(--ads-accent);
    font-size: 0.92rem;
    font-weight: 800;
    letter-spacing: 0.055em;
    text-transform: uppercase;
}}
.ads-bolum-no {{
    display: inline-flex;
    align-items: center;
    justify-content: center;
    width: 1.42rem;
    height: 1.42rem;
    margin-right: 0.5rem;
    border-radius: 50%;
    background: var(--ads-accent);
    color: var(--ads-on-accent);
    font-size: 0.78rem;
    font-weight: 800;
    font-variant-numeric: tabular-nums;
    flex-shrink: 0;
}}
.ads-bolum-ek {{
    margin-left: 0.55rem;
    color: var(--ads-muted);
    font-size: 0.84rem;
    font-weight: 600;
    text-transform: none;
    letter-spacing: 0;
    font-variant-numeric: tabular-nums;
}}
.ads-step {{
    margin: 1rem 0 0.3rem 0;
    color: var(--ads-group);
    font-size: 0.78rem;
    font-weight: 800;
    letter-spacing: 0.07em;
    text-transform: uppercase;
}}

/* Tüm soru işareti (?) ipucu simgeleri gizlenir (ekran sunumda sade kalır). */
[data-testid="stTooltipIcon"],
[data-testid="stTooltipHoverTarget"] {{
    display: none !important;
}}

@media (prefers-reduced-motion: reduce) {{
    *, *::before, *::after {{
        transition-duration: 0.01ms !important;
        animation-duration: 0.01ms !important;
    }}
}}
</style>
"""


def apply_theme() -> None:
    """Özel parçaların stilini sayfaya ekler (her sayfa çalışmasında bir kez)."""
    st.markdown(_CSS, unsafe_allow_html=True)


def state_label(state: str) -> str:
    """"✓ Bitti" gibi simgeli durum yazısı."""
    icon, text, _ = STATES[state]
    return f"{icon} {text}"


def state_badge(state: str) -> None:
    icon, text, color = STATES[state]
    st.badge(f"{icon} {text}", color=color)
