"""
Arayüz — tema: tasarım tokenları, renkler, durum simgeleri ve CSS stili.

Renkler videodaki çizimlerle aynı anlamı taşır: yeşil başarılı, sarı uyarı, kırmızı hata ya da risk,
gri kilitli. Renk hiçbir yerde tek başına bilgi taşımaz; yanında her zaman simge ve yazı vardır.
Tüm metin ve etkileşimli sınır çiftleri WCAG 2.1 AA kontrast ölçütlerini (>= 4.5:1 metin, >= 3:1 sınır)
karşılayacak biçimde tek bir token tablosundan (COLORS -> :root CSS değişkenleri) yönetilir.
Ana renkler .streamlit/config.toml'da; burada gece otoyolu zemini, kart derinliği, yan menü, metrik
kartları, kilit kutusu, terminal ve erişilebilir odak göstergelerinin stili tanımlıdır.
"""

import streamlit as st

COLORS = {
    "background": "#0E1420",      # gece mavisi (gece otoyolu zemini)
    "panel": "#182234",           # paneller, metrikler ve girişler
    "card": "#131C2B",            # ana işlem kartı
    "sidebar": "#0A101A",         # yan menü (bir ton koyu)
    "terminal": "#090E16",        # terminal çıktı kutusu
    "accent": "#F2C230",          # şerit sarısı (ana vurgu)
    "accent_hover": "#F8D158",    # ana vurgu üzerine gelince
    "success": "#34C77B",         # videodaki şerit alanı (başarılı)
    "warning": "#F5A524",         # videodaki sarı risk (uyarı)
    "error": "#F25C61",           # videodaki şeritteki engel (WCAG AA >= 4.5:1)
    "muted": "#9AA6B8",           # ikincil yazı / kilitli / bekliyor
    "text": "#EAF0F7",            # ana metin
    "text_strong": "#FFFFFF",     # kart başlığı
    "border": "#2B3A52",          # yüzey ayırıcı çizgi
    "border_strong": "#566E91",   # etkileşimli/hover sınırı (WCAG 1.4.11 >= 3:1)
    "group": "#82BEFA",           # liste ve şerit grup başlıkları
    "help": "#B297FF",            # açıklama düğmesi (?)
    "help_hover": "#C8B3FF",      # açıklama düğmesi üzerine gelince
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
    --ads-success: {COLORS['success']};
    --ads-warning: {COLORS['warning']};
    --ads-error: {COLORS['error']};
    --ads-muted: {COLORS['muted']};
    --ads-text: {COLORS['text']};
    --ads-text-strong: {COLORS['text_strong']};
    --ads-border: {COLORS['border']};
    --ads-border-strong: {COLORS['border_strong']};
    --ads-group: {COLORS['group']};
    --ads-help: {COLORS['help']};
    --ads-help-hover: {COLORS['help_hover']};
    --ads-radius-sm: 8px;
    --ads-radius-md: 10px;
    --ads-radius-lg: 14px;
    --ads-shadow-card: 0 12px 30px rgba(4, 8, 16, 0.42), inset 0 1px 0 rgba(255, 255, 255, 0.04);
    --ads-shadow-metric: 0 4px 12px rgba(4, 8, 16, 0.24);
    --ads-ease: 150ms ease;
}}

/* Zemin: gece otoyolu — sol üstte hafif sarı (far), sağ üstte hafif mavi (sokak lambası) ışık. */
[data-testid="stAppViewContainer"] {{
    background:
        radial-gradient(1100px 520px at 8% -10%, rgba(242, 194, 48, 0.075), transparent 60%),
        radial-gradient(920px 600px at 104% -6%, rgba(130, 190, 250, 0.095), transparent 56%),
        var(--ads-bg);
}}
[data-testid="stHeader"] {{ background: transparent; }}

/* Ana içerik alanı: geniş ekranlarda dengeli okuma genişliği ve ferah boşluk. */
[data-testid="stMainBlockContainer"] {{
    max-width: 1380px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}}

/* Yan menü: bir ton koyu zemin, net sınır ve sabit açma/kapama kontrolleri. */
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
    background: rgba(242, 194, 48, 0.12);
    border-left: 3px solid var(--ads-accent);
}}
[data-testid="stSidebar"] p {{
    font-variant-numeric: tabular-nums;
}}

/* İşlem kartı: derinlikli yüzey, dengeli iç boşluk ve net kenarlık. */
[class*="st-key-ads_kart"] {{
    background: var(--ads-card);
    border-color: var(--ads-border) !important;
    border-radius: var(--ads-radius-lg) !important;
    padding: 1.2rem 1.4rem 1.35rem 1.4rem !important;
    box-shadow: var(--ads-shadow-card);
}}

/* Kilit kutusu: eksik önkoşulu tek bakışta ayırt eden kehribar sol şerit. */
[class*="st-key-ads_kilit_"] {{
    background: rgba(245, 165, 36, 0.06);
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
    color: var(--ads-bg) !important;
    font-weight: 700 !important;
    border-radius: var(--ads-radius-sm) !important;
    transition: background var(--ads-ease), box-shadow var(--ads-ease), transform var(--ads-ease);
}}
button[data-testid="stBaseButton-primary"]:hover:not(:disabled) {{
    background: var(--ads-accent-hover) !important;
    box-shadow: 0 4px 16px rgba(242, 194, 48, 0.28);
}}
button[data-testid="stBaseButton-secondary"] {{
    border-color: var(--ads-border) !important;
    border-radius: var(--ads-radius-sm) !important;
    transition: border-color var(--ads-ease), background var(--ads-ease);
}}
button[data-testid="stBaseButton-secondary"]:hover:not(:disabled) {{
    border-color: var(--ads-border-strong) !important;
    background: rgba(255, 255, 255, 0.04) !important;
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
    background: rgba(10, 16, 26, 0.35);
    transition: border-color var(--ads-ease);
}}
[data-testid="stExpander"]:hover {{
    border-color: var(--ads-border-strong) !important;
}}
[data-testid="stPopoverBody"] {{
    border: 1px solid var(--ads-border-strong) !important;
    border-radius: var(--ads-radius-md) !important;
    box-shadow: 0 12px 28px rgba(4, 8, 16, 0.52);
}}
[data-testid="stVideo"],
[data-testid="stImage"] img {{
    border-radius: var(--ads-radius-md);
}}
[data-testid="stDataFrame"] {{
    border-radius: var(--ads-radius-md);
    overflow: hidden;
}}

/* Terminal kutusu: net monospace tipografi ve koyu kaydırma çubuğu. */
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
.ads-terminal .ads-cmd {{ color: var(--ads-accent); }}
.ads-terminal .ads-error {{ color: var(--ads-error); font-weight: 600; }}
.ads-terminal .ads-warning {{ color: var(--ads-warning); font-weight: 600; }}

/* Başlık hiyerarşisi: sayfa (sarı), kart (beyaz + sarı numara), numaralı bölüm (sarı), grup (açık mavi). */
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
    color: var(--ads-bg);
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

/* Açıklama düğmesi (?): mor, yuvarlak, oksuz, kolay hedeflenebilir. */
[class*="st-key-ads_not_"] button {{
    min-height: 0;
    height: 1.58rem;
    width: 1.58rem;
    padding: 0;
    border: none;
    border-radius: 50%;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    background: var(--ads-help);
    color: var(--ads-bg);
    box-shadow: 0 0 0 3px rgba(178, 151, 255, 0.2);
    transition: background var(--ads-ease), box-shadow var(--ads-ease), transform var(--ads-ease);
}}
[class*="st-key-ads_not_"] button:hover {{
    background: var(--ads-help-hover);
    color: var(--ads-bg);
    box-shadow: 0 0 0 4px rgba(178, 151, 255, 0.32);
    transform: translateY(-1px);
}}
[class*="st-key-ads_not_"] button p {{
    margin: 0;
    font-size: 0.85rem;
    font-weight: 800;
    line-height: 1;
}}
[class*="st-key-ads_not_"] button [aria-hidden="true"] {{ display: none; }}
[data-testid="stTooltipIcon"] svg,
[data-testid="stTooltipHoverTarget"] svg {{ color: var(--ads-help); }}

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
