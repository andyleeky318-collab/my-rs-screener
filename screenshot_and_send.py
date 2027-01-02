"""
Opens the deployed Streamlit app, wakes it up if asleep, waits for the
script to FINISH computing (detected purely by the top-right "running/stop"
status widget -- the one next to the "Fork" button -- appearing then
disappearing), then walks through the page section-by-section and sends
each section as its OWN Telegram photo (never combined/stitched).

- Screenshot 1 is always the very top of the page.
- Every screenshot excludes the sidebar (cropped, not scaled -- full native
  resolution of the main content column only).
- Subsequent screenshots are triggered by scrolling to + locating each
  keyword/heading in SECTION_KEYWORDS, in page order. Each keyword is
  RETRIED for a few seconds in case the section hasn't rendered yet.
- Hard cutoff: the ENTIRE run (load-wait + all captures) must finish within
  MAX_RUNTIME_SECONDS (10 minutes). If the cutoff hits mid-way, whatever
  hasn't been captured yet is simply skipped.
- The whole run is wrapped in try/except with full traceback logging so a
  single unexpected error can no longer silently kill the script after
  only the first screenshot.
- TradingView capture: if login, navigation, or any step times out /
  errors, the script no longer just skips the photo -- it takes whatever
  is currently on screen and sends THAT to Telegram instead, with a
  caption noting it's a fallback capture, so you always get something.

Env vars required (set as GitHub Actions secrets):
  STREAMLIT_APP_URL   e.g. https://your-app-name.streamlit.app
  TELEGRAM_BOT_TOKEN
  TELEGRAM_CHAT_ID
"""

import html
import os
import time
import traceback
import requests
from playwright.sync_api import sync_playwright
import io
import json
from datetime import date, datetime, timedelta, timezone
from PIL import Image
import re
import zipfile

LOGIN_BUTTON_RE = re.compile(r"^\s*(log\s*in|sign\s*in)\s*$", re.I)

APP_URL   = os.environ["STREAMLIT_APP_URL"]
BOT_TOKEN = os.environ["TELEGRAM_BOT_TOKEN"]
CHAT_ID   = os.environ["TELEGRAM_CHAT_ID"]

TV_EMAIL     = os.environ.get("TRADINGVIEW_EMAIL")
TV_PASSWORD  = os.environ.get("TRADINGVIEW_PASSWORD")
TV_CHART_URL = os.environ.get("TRADINGVIEW_CHART_URL") 

TV_LOGIN_TIMEOUT_MS = 30000
TV_CHART_SETTLE_SECONDS = 10

# Polymarket: each run picks the most traded (last 7 days) open question about
# the stock market as a whole. The topic lists are tried in order: Fed / rates
# is only used when no stock market question is open, because its volume is so
# high that it would win every day. Matched against the event title.
POLYMARKET_TAGS = ["stocks", "finance", "economy", "ai"]
POLYMARKET_TOPICS = [
    re.compile(r"S&P|\bSPX\b|\bSPY\b|Nasdaq|\bNDX\b|\bQQQ\b|Dow Jones|Russell 2000|\bVIX\b|stock market|bear market"
               r"|market crash|circuit breaker|recession|AI bubble|AI model", re.I),
    re.compile(r"\bFed\b|rate (cut|hike)", re.I),
]
POLYMARKET_MIN_DAYS_LEFT = 7             # skips questions about to end (and the daily up / down ones)
POLYMARKET_CHANCE_RANGE  = (0.03, 0.97)  # outside this the question is as good as decided
# Used if the API lookup fails; runs until 31 Dec 2027.
POLYMARKET_FALLBACK = ("nyse-marketwide-circuit-breaker-by-december-31-2027",
                       "NYSE marketwide circuit breaker by December 31?")
POLYMARKET_SETTLE_SECONDS = 4

VIEWPORT_WIDTH  = 1600
VIEWPORT_HEIGHT = 1200

MAX_RUNTIME_SECONDS   = 35 * 60   # hard cutoff for the ENTIRE run
SCROLL_SETTLE_SECONDS = 3         # let charts / custom HTML components re-render after a scroll

# How long (seconds) to keep retrying to find a single section keyword
# before giving up on it. Content can still be streaming in even after
# the "stop" widget has cleared.
SECTION_SEARCH_TIMEOUT = 160
SECTION_SEARCH_POLL    = 3

# How long to wait, at the very start, for the "running/stop" status widget
# to actually appear at least once. If it never appears within this window
# we assume the app was already idle/awake and move on (rather than
# treating "widget not found yet" as "already finished").
RUNNING_WIDGET_APPEAR_TIMEOUT = 45

# Once the widget has appeared, how long to wait for it to disappear again
# (i.e. the run to actually finish) before giving up and proceeding anyway.
FINISH_TIMEOUT_SECONDS = 8 * 60

SECTION_TOP_OFFSET_PX = 20

# Extra external (non-Streamlit) sites to screenshot AFTER all Streamlit
# sections above are done -- walked through IN ORDER, each just the top of
# the page (landing view, full width -- no sidebar to crop here), sent as
# its own separate Telegram photo. Heavier JS-rendered sites get a longer
# settle time since they keep rendering well after domcontentloaded.
# Tuple: (url, caption, settle_seconds, use_stealth)
# use_stealth applies the realistic-UA / webdriver-hiding mitigation below
# -- only turned on for sites running bot-verification checks (Finviz),
# everything else keeps Playwright's plain default page behavior.
EXTRA_SCREENSHOTS = [
    ("https://stockbee.blogspot.com/p/mm.html",
     "Stockbee", 3, True, "Primary Breadth Indicators"),
    ("https://docs.google.com/spreadsheets/d/1ZkNk5A5nPQGGSK00eAOlroGmJi2wVHPwdz3LAYAVb7U/edit?gid=0#gid=0",
     "Market Monitor Traffic Light", 8, False, None),
    #("https://stockcharts.com/sc3/ui/?s=%24USHL5",
    # "$USHL5", 8, False, None),
    ("https://fullstackinvestor.co/dashboard",
     "Market Dashboard", 8, False, None),
    # ("https://stockcharts.com/freecharts/candleglance.html?SPY,XLY,XLC,XLK,XLI,XLB,XLE,XLP,XLV,XLU,XLF|C|B14|1",
    #  "Sector RS", 8, False, None),
    ("https://aistockbubbleindex.com/",
     "AI Bubble", 8, False, None),
    ("https://edition.cnn.com/markets/fear-and-greed",
     "Fear & Greed", 8, True, None),
    ("https://finviz.com/map",
     "S&P 500 Map", 12, True, None),
    #  ("https://leveluptools.net/pulse/",
    #  "Pulse", 12, False, None),
]
#("https://stockcharts.com/freecharts/candleglance.html?SPY,XLY,XLC,XLK,XLI,XLB,XLE,XLP,XLV,XLU,XLF|C|B14|1",
#"Sector RS", 8, False, None),
EXTRA_PAGE_LOAD_TIMEOUT  = 30000  # ms

# Realistic desktop Chrome UA + a small init script that hides the
# "navigator.webdriver" flag Playwright's headless Chromium exposes by
# default. Some sites (e.g. Finviz) run Cloudflare-style bot-verification
# challenges that key off exactly this kind of automation fingerprint --
# this doesn't guarantee a pass, but it's the standard mitigation.
STEALTH_USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
)
STEALTH_INIT_SCRIPT = "Object.defineProperty(navigator, 'webdriver', { get: () => undefined });"

WAKE_BUTTON_TEXTS = [
    "Yes, get this app back up!",
    "Get this app back up",
    "Wake app up",
    "Wake up",
]

# Order matters -- should match the order these sections physically appear
# top-to-bottom on the page. Each entry is matched against visible text
# (substring, case-sensitive-ish via Playwright's text engine) anywhere on
# the page, including SVG text (e.g. Plotly chart titles).
SECTION_KEYWORDS = [
    "New Highs vs New Lows",
    "Refresh Theme Insight",
    #"Setup =",
    "Volume Cluster [",
    #"Distribution Cluster [",
    "New Highs / New Lows by Theme",
    "Rank-Then-Blend Comp RS",
    "as one chart",                         # group candle chart (GROUP_CHART_NAME in app.py)
    "Weekly vs Monthly",
    "Stages",
    #"Market Regime",
    "Minervini (Positive Pct",
    "RS Leader = Long term",
    #"Retry AI Analysis",
    "True Market Leader",
    "TML Alert (TV 1230)",
    #"PPP = Opportunity",
    #"Downtrend Line Breakout =",
    "Short Playbook (",
    #"KY v1 New Strategies",
    "RS NH B4 Price = Opportunity",
    #"Gapper Earning Drift = Opportunity",
    "Early Bull = buyable",
    "Two Botak = Short term Group burst",
    "Engulfing = HL",
    #"3x Engulfing",
    "PowerTrend = Thematic Parabolic",
    "Volatility = ",
    "Value Trap = ",
    #"First Pullback After New High",
    "SPY RSI(2)",
    "Breakup of Character",
    "Breakdown of Character",
    "Biggest Move Today",
    "Gap Up (",
    "Long Bottom Wick Cluster (",
    "Pie Chart",
    #"ETF Ratio",
    "Pullback Setup Quality",
    "Breakout Count",
    "Gap Tracker",
    "Quant Sentiment",
    #"Setup Quality",
    "Tickers named on X",
    #"Ticker mentions per day", #TBR
    "Upcoming Earnings",
    "Relative Rotation Graph",
    "Sector Strength Heatmap",
    "Stage Distribution by Industry",
    "Accumulation Rating",
    "Finviz Industry Rotation Report",
    #"Leveraged ETF Bull",
    "Market Internal",
    "Correction Tracker",
    "Risk Boost",
    #"Healthy Pullback vs Deterioration",
    #"Breakout Health (",
    "Lazy Exposure",
    "Lazy Table",
    "Lazy Charts",
    "Breakdown of Characters",
    "Stage 2 vs Stage 4",
    "AI Market Verdict",
    "CurSir — Sector Rotation",
    "Statistically strong",
    #"Secular Bull Bear",
    "CurSir — Breadth Gates for the Trading Bots",
    "Leveraged ETF Heat Gauge",
    "Bull vs Bear by Avg $ Volume tier",
    "Extreme-IV Option-Selling Screener",
    #"SetupFactory - Calm in Turbulence",
    "SetupFactory - Theme Analysis Terminal",
    "Theme to analyse",
    "SetupFactory - Breadth Tiers & Risk-On Ratios",
    "SetupFactory - Regime Score, Dispersion & Titanic Warning",
    #"Holding: not above the 5 SMA yet",
    #"KQ condition odds",
    #"TML Alert (TV 1230)",
    "Test Time",
    "Asia Themes vs Top US Industry Groups",
]

# The very last text on the page (last line of app.py). Its presence anywhere in the
# DOM (main frame or iframes) is used as the "whole page has fully loaded"
# signal -- we hold off on ALL screenshots (including the top-of-page one)
# until this is found, so we never capture a section that's still streaming in.
FINAL_SECTION_KEYWORD = "End of page"

# How long to wait for FINAL_SECTION_KEYWORD to show up before giving up and
# capturing anyway (falls back gracefully rather than blocking forever).
# Quant Sentiment has been observed to take up to ~8 minutes to appear, so
# this is set with some buffer above that.
FULL_LOAD_TIMEOUT_SECONDS = 15 * 60
FULL_LOAD_POLL_SECONDS    = 3


class Deadline:
    """Simple global stopwatch enforcing the 10-minute hard cutoff."""

    def __init__(self, seconds):
        self.end = time.monotonic() + seconds

    def remaining(self):
        return self.end - time.monotonic()

    def expired(self):
        return self.remaining() <= 0


deadline = Deadline(MAX_RUNTIME_SECONDS)
ALL_SCREENSHOT_BYTES = []
FAILED_SENDS = []   # captions / filenames captured fine but never accepted by Telegram

TELEGRAM_SEND_ATTEMPTS         = 3
TELEGRAM_RETRY_WAIT_SECONDS    = 3    # 3s after the 1st failure, 6s after the 2nd
TELEGRAM_MAX_RETRY_WAIT_SECONDS = 60

def _tv_login_done(page):
    """Login is done when we've left /accounts/signin OR the password field is gone."""
    try:
        if "/accounts/signin" not in page.url:
            return True
    except Exception:
        pass
    try:
        if page.locator('input[name="id_password"]').count() == 0:
            return True
    except Exception:
        pass
    return False


def _tv_wait_login_done(page, seconds):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if _tv_login_done(page):
            return True
        time.sleep(0.5)
    return False

def telegram_post(method, label, timeout, **kwargs):
    """
    POST to the Telegram bot API, trying up to TELEGRAM_SEND_ATTEMPTS times.
    Retries dropped connections / timeouts, 429 (waits as long as Telegram
    asks, capped) and 5xx. Any other error (e.g. 400 bad image) would fail
    the same way again, so it is not retried. Returns True if it was sent.
    """
    for attempt in range(1, TELEGRAM_SEND_ATTEMPTS + 1):
        wait = TELEGRAM_RETRY_WAIT_SECONDS * attempt
        try:
            resp = requests.post(f"https://api.telegram.org/bot{BOT_TOKEN}/{method}",
                                 timeout=timeout, **kwargs)
            if resp.status_code == 200:
                return True
            error = f"{resp.status_code} {resp.text}"
            retryable = resp.status_code == 429 or resp.status_code >= 500
            if resp.status_code == 429:
                try:
                    wait = int(resp.json()["parameters"]["retry_after"]) + 1
                except Exception:
                    pass
        except Exception as e:
            error = str(e).replace(BOT_TOKEN, "***")  # request errors can contain the URL
            retryable = isinstance(e, requests.exceptions.RequestException)

        print(f"Telegram send failed for '{label}' "
              f"(attempt {attempt}/{TELEGRAM_SEND_ATTEMPTS}): {error}")
        if not retryable or attempt == TELEGRAM_SEND_ATTEMPTS:
            return False
        time.sleep(min(wait, TELEGRAM_MAX_RETRY_WAIT_SECONDS))
    return False


def send_photo(image_bytes, caption):
    """Send exactly ONE screenshot to Telegram. Never combine/stitch."""
    if not image_bytes:
        print(f"Skipping empty image for '{caption}'")
        return
    ALL_SCREENSHOT_BYTES.append(image_bytes)
    if telegram_post(
        "sendPhoto", caption, 60,
        data={"chat_id": CHAT_ID, "caption": caption[:1024]},
        files={"photo": ("screenshot.png", image_bytes, "image/png")},
    ):
        print(f"Sent: {caption}")
    else:
        FAILED_SENDS.append(caption)

def send_document(file_bytes, filename, caption, mime="application/pdf"):
    """Send a file (the consolidated PDF, the HTML copy) to Telegram as a document."""
    if not file_bytes:
        print(f"Skipping empty document for '{caption}'")
        return
    if telegram_post(
        "sendDocument", filename, 120,
        data={"chat_id": CHAT_ID, "caption": caption[:1024]},
        files={"document": (filename, file_bytes, mime)},
    ):
        print(f"Sent document: {filename}")
    else:
        FAILED_SENDS.append(filename)


def build_and_send_consolidated_pdf():
    """
    Consolidate every screenshot captured this run (in the exact order they
    were sent to Telegram) into a single multi-page PDF, one screenshot per
    page. Each page is sized to that screenshot's own native pixel
    dimensions -- no resizing/scaling/cropping -- so every image fills its
    page at full resolution with its aspect ratio untouched. Non-fatal: any
    failure here only skips the PDF, it never affects the photos already sent.
    """
    if not ALL_SCREENSHOT_BYTES:
        print("No screenshots captured this run -- skipping PDF consolidation.")
        return

    try:
        pil_pages = []
        for img_bytes in ALL_SCREENSHOT_BYTES:
            img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
            pil_pages.append(img)

        buf = io.BytesIO()
        pil_pages[0].save(buf, format="PDF", save_all=True, append_images=pil_pages[1:])
        pdf_bytes = buf.getvalue()

        filename = f"{date.today().strftime('%Y-%m-%d')}.pdf"
        send_document(pdf_bytes, filename, f"{date.today().strftime('%Y-%m-%d')}")
    except Exception as e:
        print(f"Failed to build/send consolidated PDF: {e}")
        traceback.print_exc()


# ── Scrollable HTML copy of the whole page ───────────────────────────────────
# One self-contained file, sent after the PDF: the page as it looks once it has
# fully loaded, without the sidebar. Styles, fonts, tables and charts are inside
# the file, so it opens offline in any browser. It is a copy: expanders, tabs
# and the copy buttons work, but nothing that needs the app to recompute does.
HTML_COPY_NAME      = "Scrollable HTML version"
HTML_COPY_MAX_BYTES = 49_000_000        # Telegram bots can send up to 50 MB; a bigger file is zipped

PAGE_TO_HTML_JS = r"""
async (title) => {
  const main = document.querySelector('[data-testid="stMain"]');
  if (!main) return null;
  const width = Math.round(main.getBoundingClientRect().width);
  const abs = (u, base) => { try { return new URL(u, base || document.baseURI).href; } catch (e) { return u; } };
  const toData = async url => {
    try {
      const r = await fetch(url, {signal: AbortSignal.timeout(10000)});
      if (!r.ok) return null;
      const blob = await r.blob();
      return await new Promise((ok, no) => {
        const f = new FileReader(); f.onload = () => ok(f.result); f.onerror = no; f.readAsDataURL(blob);
      });
    } catch (e) { return null; }
  };

  // 0. tables and charts in a closed tab or expander are not drawn until it opens: open them all, and close them in the copy
  const closedTabs = [...main.querySelectorAll('[role=tabpanel]')].filter(el => getComputedStyle(el).display === 'none');
  const closedBoxes = [...main.querySelectorAll('details:not([open])')];
  for (const el of closedTabs) { el.hidden = false; el.style.setProperty('display', 'block', 'important'); el.dataset.copyClosed = '1'; }
  for (const el of closedBoxes) { el.open = true; el.dataset.copyClosed = '1'; }
  if (closedTabs.length + closedBoxes.length) await new Promise(ok => setTimeout(ok, 5000));

  // 1. copy the main column; what the browser keeps outside the HTML (canvas pixels, typed values) is added by hand
  const copy = main.cloneNode(true);
  const pairs = sel => { const c = copy.querySelectorAll(sel); return [...main.querySelectorAll(sel)].map((el, i) => [el, c[i]]); };
  for (const [el, c] of pairs('input,textarea,select')) {
    if (el.matches('textarea')) c.textContent = el.value;
    else if (el.matches('select')) [...c.options].forEach((o, i) => o.toggleAttribute('selected', el.options[i].selected));
    else if (/checkbox|radio/.test(el.type)) c.toggleAttribute('checked', el.checked);
    else c.setAttribute('value', el.value);
  }
  for (const [el, c] of pairs('a[href]')) c.setAttribute('href', el.href);
  for (const [el, c] of pairs('iframe')) if (!el.hasAttribute('srcdoc') && el.src) c.setAttribute('src', el.src);
  await Promise.all(pairs('img').map(async ([el, c]) => {
    const src = el.currentSrc || el.src;
    if (!src || src.startsWith('data:')) return;
    c.removeAttribute('srcset'); c.removeAttribute('loading');
    c.setAttribute('src', await toData(src) || src);
  }));
  for (const [el, c] of pairs('canvas')) {
    let data = '';
    try { if (el.width && el.height) data = el.toDataURL('image/png'); } catch (e) {}
    if (!data) { c.remove(); continue; }
    const img = document.createElement('img');
    for (const a of c.attributes) if (/^(class|style)$/.test(a.name)) img.setAttribute(a.name, a.value);
    if (el.clientWidth) { img.style.width = el.clientWidth + 'px'; img.style.height = el.clientHeight + 'px'; }
    img.style.maxWidth = 'none';
    img.src = data;
    c.replaceWith(img);
  }
  copy.querySelectorAll('script,style,link').forEach(e => e.remove());
  copy.querySelectorAll('[data-copy-closed]').forEach(e => {
    if (e.matches('details')) e.open = false; else e.style.setProperty('display', 'none');
  });

  // 2. all styles, in page order (many exist only in memory); of the fonts only those in use
  const clean = f => f.replace(/["']/g, '').toLowerCase().trim();
  const used = new Set([...document.fonts].filter(f => f.status === 'loaded').map(f => clean(f.family)));
  const fontData = new Map();
  const inlineFont = async (rule, base) => {
    const family = rule.match(/font-family\s*:\s*([^;}]+)/i);
    if (!family || !used.has(clean(family[1]))) return '';
    for (const m of [...rule.matchAll(/url\(\s*["']?([^"')]+)["']?\s*\)/g)]) {
      if (m[1].startsWith('data:')) continue;
      const url = abs(m[1], base);
      if (!fontData.has(url)) fontData.set(url, toData(url));
      rule = rule.replace(m[0], `url("${await fontData.get(url) || url}")`);
    }
    return rule;
  };
  let css = '';
  for (const sheet of [...document.styleSheets, ...document.adoptedStyleSheets]) {
    const own = sheet.ownerNode, base = sheet.href || document.baseURI;
    if (own && own.closest('svg')) continue;
    let text = own && own.tagName === 'STYLE' ? own.textContent.trim() : '';
    if (!text) {
      try { text = [...sheet.cssRules].map(r => r.cssText).join('\n'); }
      catch (e) { if (sheet.href) css += `@import url("${sheet.href}");\n`; continue; }
    }
    for (const m of [...text.matchAll(/@font-face\s*\{[^}]*\}/g)]) text = text.replace(m[0], () => '');
    css += text + '\n';
    let rules = [];
    try { rules = [...sheet.cssRules]; } catch (e) {}
    for (const r of rules) if (r instanceof CSSFontFaceRule) css += await inlineFont(r.cssText, base) + '\n';
  }

  // 3. the same parents around the column (they carry colours and fonts), now as a normal page that scrolls
  const plain = 'position:relative;inset:auto;display:block;width:100%;height:auto;min-height:0;max-height:none;overflow:visible;';
  const shell = el => { const e = el.cloneNode(false); e.setAttribute('style', (e.getAttribute('style') || '') + ';' + plain); return e; };
  copy.setAttribute('style', (copy.getAttribute('style') || '') + ';' + plain);
  let node = copy;
  for (let el = main.parentElement; el && el !== document.body; el = el.parentElement) {
    const s = shell(el); s.appendChild(node); node = s;
  }
  const attrs = el => [...el.attributes].map(a => ` ${a.name}="${a.value.replace(/&/g, '&amp;').replace(/"/g, '&quot;')}"`).join('');
  const bg = getComputedStyle(document.querySelector('[data-testid="stApp"]') || document.body).backgroundColor;
  const here = location.href.split('#')[0] + '#';                    // chart clip paths can hold the page address
  const body = node.outerHTML.split(here).join('#');
  const tabs = `document.addEventListener('click', e => {
    const tab = e.target.closest('[role=tab]'); if (!tab) return;
    const list = tab.closest('[role=tablist]'), on = list.querySelector('[role=tab][aria-selected=true]');
    const panel = t => t && document.getElementById(t.getAttribute('aria-controls'));
    if (!panel(tab) || tab === on) return;
    if (panel(on)) { panel(on).hidden = true; panel(on).style.display = 'none'; }
    if (on) { on.setAttribute('aria-selected', 'false'); [on.className, tab.className] = [tab.className, on.className]; }
    panel(tab).hidden = false; panel(tab).removeAttribute('inert'); panel(tab).style.display = 'block'; tab.setAttribute('aria-selected', 'true');
  });`;
  return `<!DOCTYPE html>\n<html${attrs(document.documentElement)}><head><meta charset="utf-8">`
    + `<meta name="viewport" content="width=${width}"><title>${title}</title>`
    + `<style>${css.replace(/<\/style/gi, '<\\/style')}</style>`
    + `<style>html,body{height:auto!important;min-height:0!important;overflow:visible!important;position:static!important;background:${bg}!important}`
    + `body{width:${width}px!important;margin:0 auto!important}[data-baseweb=tab-highlight]{display:none!important}[role=tab][aria-selected=true]{box-shadow:inset 0 -2px #ff4b4b}</style>`
    + `</head><body${attrs(document.body)}>${body}<script>${tabs}</` + `script></body></html>`;
}
"""


def capture_page_html(page):
    """Return the whole app page as one HTML file (bytes), or None. Never raises."""
    for frame in page.frames:               # on Streamlit Cloud the app sits in an iframe
        try:
            text = frame.evaluate(PAGE_TO_HTML_JS, f"RS Screener {date.today():%Y-%m-%d}")
        except Exception as e:
            print(f"HTML copy: frame skipped: {str(e)[:300]}")
            continue
        if text:
            data = text.encode("utf-8", "replace")
            print(f"HTML copy captured: {len(data) / 1e6:.1f} MB")
            return data
    print("HTML copy: app page not found -- skipping.")
    return None


def send_page_html(html_bytes):
    """Send the HTML copy to Telegram (zipped when it is over the size limit)."""
    if not html_bytes:
        return
    name = f"{date.today():%Y-%m-%d}.html"
    if len(html_bytes) <= HTML_COPY_MAX_BYTES:
        send_document(html_bytes, name, f"{HTML_COPY_NAME} (open in a browser)", "text/html")
        return
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr(name, html_bytes)
    send_document(buf.getvalue(), f"{name}.zip", f"{HTML_COPY_NAME} (unzip, then open in a browser)", "application/zip")


def try_wake_app(page):
    """Click through Streamlit Community Cloud's sleep-screen prompt if present."""
    for text in WAKE_BUTTON_TEXTS:
        try:
            btn = page.get_by_text(text, exact=False)
            if btn.count() > 0 and btn.first.is_visible():
                print(f"Found wake-up prompt ('{text}'), clicking it...")
                btn.first.click()
                time.sleep(10)
                return True
        except Exception:
            continue
    return False


def hide_fixed_chrome(page):
    """Hide fixed header/toolbar/deploy-badge elements so they don't appear in slices."""
    try:
        page.add_style_tag(content="""
            header[data-testid="stHeader"] { display: none !important; }
            [data-testid="stToolbar"] { display: none !important; }
            [data-testid="stDecoration"] { display: none !important; }
            [class*="viewerBadge"] { display: none !important; }
            [data-testid*="Badge"] { display: none !important; }
        """)
    except Exception as e:
        print(f"hide_fixed_chrome failed (non-fatal): {e}")


def find_text_anywhere(page, keyword):
    """
    Search for `keyword` in the main page AND in every iframe on the page.
    Custom HTML/Plotly components in Streamlit are often rendered inside an
    <iframe>, and Playwright's page.get_by_text() only searches the main
    frame by default.
    Returns a Locator you can scroll_into_view_if_needed() on, or None.
    """
    try:
        locator = page.get_by_text(keyword, exact=False)
        if locator.count() > 0:
            return locator.first
    except Exception as e:
        print(f"Main-frame lookup error for '{keyword}': {e}")

    try:
        for frame in page.frames:
            if frame == page.main_frame:
                continue
            try:
                flocator = frame.get_by_text(keyword, exact=False)
                if flocator.count() > 0:
                    return flocator.first
            except Exception:
                continue
    except Exception as e:
        print(f"Frame enumeration error for '{keyword}': {e}")

    return None


def is_app_running(page):
    """
    Streamlit shows a status widget (spinner + "Stop" button, next to the
    "Fork" button) in the top-right corner while the script is actively
    executing. It disappears once the run fully completes. This is the
    ONLY signal we use to decide the app has finished rendering.
    """
    try:
        widget = page.locator('[data-testid="stStatusWidget"]')
        if widget.count() == 0:
            return False
        return widget.first.is_visible()
    except Exception:
        return False


def wait_for_running_widget_to_appear(page, timeout_seconds):
    """
    Wait for the "stop" indicator to show up at least once. Prevents
    mistaking "hasn't started yet" for "already finished".
    Returns True if it appeared, False if it never showed (app was
    probably already idle/awake).
    """
    start = time.monotonic()
    while time.monotonic() - start < timeout_seconds:
        if is_app_running(page):
            print(f"Detected app actively running after {time.monotonic() - start:.0f}s")
            return True
        time.sleep(2)
    print("Running indicator never appeared -- assuming app was already idle.")
    return False


def wait_for_app_to_finish(page, timeout_seconds):
    """
    Poll until the "stop" widget disappears (script finished), confirming
    twice in a row to avoid a brief gap between reruns being mistaken for
    "done", or until timeout.
    """
    start = time.monotonic()
    while time.monotonic() - start < timeout_seconds:
        if not is_app_running(page):
            time.sleep(2)
            if not is_app_running(page):
                print(f"App finished computing after {time.monotonic() - start:.0f}s")
                return True
        time.sleep(3)
    print("Timed out waiting for the app to finish computing -- proceeding anyway.")
    return False


def wait_for_full_content_loaded(page, timeout_seconds):
    """
    Wait until the LAST section keyword (FINAL_SECTION_KEYWORD, e.g.
    "Quant Sentiment") is found anywhere on the page (main frame or any
    iframe). Since sections render top-to-bottom, this being present means
    everything above it has also finished streaming in -- so it's safe to
    start taking screenshots from the top of the page onward.
    Falls back to proceeding anyway if it never appears within the timeout.
    """
    start = time.monotonic()
    while time.monotonic() - start < timeout_seconds:
        if find_text_anywhere(page, FINAL_SECTION_KEYWORD) is not None:
            print(f"Final section '{FINAL_SECTION_KEYWORD}' detected after "
                  f"{time.monotonic() - start:.0f}s -- page fully loaded. "
                  f"Waiting 30s for it to fully settle...")
            time.sleep(30)
            return True
        # Bail out early if Streamlit Cloud is stuck on its slow/asleep screen,
        # so the caller can reload instead of burning the whole timeout.
        if time.monotonic() - start > 60 and page_has_slow_marker(page):
            print("Slow/asleep screen detected while waiting for final section -- aborting wait early.")
            return False
        time.sleep(FULL_LOAD_POLL_SECONDS)
    print(f"Timed out after {timeout_seconds:.0f}s waiting for final section "
          f"'{FINAL_SECTION_KEYWORD}' -- proceeding with captures anyway.")
    return False


def get_sidebar_right_edge(page):
    """
    Return the x-coordinate (px) where the main content area begins,
    i.e. the right edge of the sidebar (which starts with 'Settings').
    Falls back to 0 (no crop) if the sidebar can't be found.
    """
    try:
        sidebar = page.locator('[data-testid="stSidebar"]')
        if sidebar.count() > 0 and sidebar.first.is_visible():
            box = sidebar.first.bounding_box()
            if box:
                return int(box["x"] + box["width"])
    except Exception:
        pass
    return 240


def screenshot_main_content(page, sidebar_right):
    """
    Screenshot the current viewport, clipped to exclude the sidebar.
    This is a native-resolution crop (via Playwright's clip option) --
    no resizing, scaling, or stitching involved.
    """
    clip = {
        "x": sidebar_right,
        "y": 0,
        "width": max(VIEWPORT_WIDTH - sidebar_right, 1),
        "height": VIEWPORT_HEIGHT,
    }
    try:
        return page.screenshot(clip=clip)
    except Exception as e:
        print(f"Screenshot failed: {e}")
        return None


def capture_and_send_top(page, sidebar_right):
    try:
        page.evaluate("window.scrollTo(0, 0)")
    except Exception as e:
        print(f"scrollTo(0,0) failed (non-fatal): {e}")
    time.sleep(SCROLL_SETTLE_SECONDS)
    img_bytes = screenshot_main_content(page, sidebar_right)
    send_photo(img_bytes, "Top of page")


def capture_and_send_section(page, sidebar_right, keyword):
    """
    Poll for up to SECTION_SEARCH_TIMEOUT seconds looking for the keyword
    (main frame + all iframes), rather than checking once. Streamlit can
    still be streaming content in even after the "stop" widget has cleared.
    """
    start = time.monotonic()
    target = None
    while time.monotonic() - start < SECTION_SEARCH_TIMEOUT:
        target = find_text_anywhere(page, keyword)
        if target is not None:
            break
        time.sleep(SECTION_SEARCH_POLL)

    if target is None:
        print(f"Section not found after {SECTION_SEARCH_TIMEOUT}s: '{keyword}' -- skipping.")
        return

    try:
        # scrollIntoView with block:'start' pins the element to the TOP of
        # the viewport (not just "somewhere visible"), so the whole section
        # below it fits in the screenshot instead of being cut off.
        target.evaluate("el => el.scrollIntoView({block: 'start', behavior: 'instant'})")
        # Give some sections extra space above the heading
        offset = 40 if keyword in (
            "New Highs vs New Lows",
            "Refresh Theme Insight",
            "Setup =",
            "Retry AI Analysis",
            "3x Engulfing",
        ) else SECTION_TOP_OFFSET_PX

        if offset:
            page.evaluate(f"window.scrollBy(0, -{offset})")
    except Exception as e:
        print(f"Could not scroll to '{keyword}': {e} -- skipping.")
        return

    time.sleep(SCROLL_SETTLE_SECONDS)
    img_bytes = screenshot_main_content(page, sidebar_right)
    send_photo(img_bytes, keyword)


# ── One-page summary: every strategy's ticker badges ─────────────────────────
# Extra photo on top of the per-section ones. It copies the badges already
# rendered in the app (same colours / glow / strikethrough), from the RS Leader
# section down to the last one, onto a separate blank page: one row per
# strategy, in page order. New sections that use the app's .ticker-badge
# style are picked up automatically. Badges inside tables (industry RS,
# accumulation, leveraged ETF) are left out.
BADGE_PAGE_CAPTION = "All strategies on one page"
BADGE_PAGE_START   = "RS Leader = Long Term"      # RS Leader and True Market Leader above PPP since 31 Dec 2026
# Sections left off the page. "Pie Chart" = the sector-ETF and MAG7 badges
# under the ETF pie chart, right above Breakout Count.
BADGE_PAGE_SKIP = [
    "Dropped from 2+ Leader Lists",
    "Long Upper Wick Cluster",
    "Pie Chart",
    "Reddit",
    "Most Mentioned Tickers",
    "Secular Bull Bear",
    "Calm in Turbulence",
]
# Titles with a count but never any ticker badges (chart / calendar / table only):
# not listed as an empty row when their count is 0.
BADGE_PAGE_NO_TICKERS = [
    "Long Bottom Wick Cluster",
    "Pullback Setup Quality",
    "Upcoming Earnings",
    "Lazy Table",
]
BADGE_PAGE_WIDTHS     = range(1100, 2001, 150)  # widen until the page is not too tall to read
BADGE_PAGE_MAX_ASPECT = 1.4                     # height / width

# Walks titles and badges in page order; each badge belongs to the last title
# above it. Returns null in frames that don't hold the app itself.
COLLECT_BADGES_JS = r"""
([startText, skip, noTickers]) => {
  const root = document.querySelector('[data-testid="stMain"]') || document.body;
  const H = 'h1,h2,h3,h4,h5,h6';
  const ZERO = /\(0(\s*(=|\+|vs|\.\.\.)\s*0?)*\)/;
  const clean = el => {
    const c = el.cloneNode(true);
    const br = c.querySelector('br');
    if (br) { while (br.nextSibling) br.nextSibling.remove(); }
    // drop the long grey notes, keep short ones such as "(Youtube Live)"
    c.querySelectorAll('[style*="font-size"]').forEach(s => {
      const px = parseFloat(s.style.fontSize);
      if (s.style.fontSize.endsWith('px') && px <= 13 && s.textContent.trim().length > 20) s.remove();
    });
    return c.textContent.replace(/\s+/g, ' ').trim().replace(/:$/, '');
  };
  const sections = [];
  let started = false, parent = '', lastTitle = null;
  const nodes = root.querySelectorAll(
    H + ',strong,b,[style*="font-weight"],.ticker-badge,div[style*="inline-flex"]');
  for (const el of nodes) {
    const current = sections[sections.length - 1];
    // Quant Sentiment draws its badges as inline-flex divs without the .ticker-badge class
    const isBadge = el.classList.contains('ticker-badge') ||
      (current && current.title.includes('Quant Sentiment') && el.style.display === 'inline-flex');
    if (isBadge) {
      if (started && !el.closest('table')) current.badges.push(el.outerHTML);
      continue;
    }
    if (el.closest('table,.ticker-badge') || el.parentElement.closest(H)) continue;
    if (lastTitle && lastTitle.contains(el)) continue;
    const isH = el.matches(H), isBold = el.matches('strong,b');
    if (isBold && el.querySelector('a')) continue;          // linked video / article title
    if (!isH && !isBold) {
      const cs = getComputedStyle(el);
      if (parseInt(cs.fontWeight) < 600 || parseFloat(cs.fontSize) < 14) continue;
    }
    const text = clean(el);
    if (!text) continue;
    if (/^\d+\/10( \(Distribution Day\))?$/.test(text)) continue;   // title inside the ETF pie chart: its badges belong to "Pie Chart" (skipped)
    if (text.includes('Blue Dot = Short term')) continue;   // a count only: the badges below it are the RS Leaders
    if (!started) {
      if (!text.includes(startText)) continue;
      started = true;
    }
    lastTitle = el;
    if (isH) parent = '';
    else if (!isBold) parent = text;
    sections.push({title: isBold && parent ? parent + ' › ' + text : text, badges: []});
  }
  if (!started) return null;
  const kept = sections.filter(s => !skip.some(k => s.title.includes(k)));
  return {
    css: [...document.querySelectorAll('style')].map(s => s.textContent)
          .filter(t => t.includes('.ticker-badge')).join('\n'),
    // a section without badges is kept when its own count is zero: (0), (0 vs 0), (0 = 0 + 0), (0 + ... + 0)
    sections: kept.filter(s => s.badges.length || (ZERO.test(s.title) &&
      !noTickers.some(k => s.title.includes(k)) &&
      // "Engulfing = HL" only repeats the total of its 2x and 3x rows
      !(s.title.includes('Engulfing = HL') && kept.some(o => o.title.startsWith('2x Engulfing'))))),
  };
}
"""


def collect_strategy_badges(page):
    """Return {css, sections} from whichever frame holds the app, or None."""
    for frame in page.frames:
        try:
            data = frame.evaluate(COLLECT_BADGES_JS, [BADGE_PAGE_START, BADGE_PAGE_SKIP, BADGE_PAGE_NO_TICKERS])
        except Exception:
            continue
        if data and any(s["badges"] for s in data["sections"]):
            return data
    return None


EMPTY_ROW = ""          # a strategy without tickers today: title only, the row stays blank


def build_badge_page_html(data):
    rows = "".join(
        f'<div class="t">{html.escape(s["title"])}</div>'
        f'<div class="b">{"".join(s["badges"]) or EMPTY_ROW}</div>'
        for s in data["sections"]
    )
    return f"""<!DOCTYPE html><html><head><meta charset="utf-8"><style>
{data["css"]}
body {{ margin:0; padding:14px 16px; background:#0e1117; color:#fafafa;
       font-family:"Source Sans Pro","Source Sans 3",Arial,"Noto Color Emoji",sans-serif; }}
h1 {{ font-size:20px; margin:0 0 8px; }}
.g {{ display:grid; grid-template-columns:230px 1fr; }}
.t, .b {{ border-top:1px solid #30363d; padding:6px 0; }}
.t {{ font-size:14px; font-weight:600; line-height:1.25; padding-right:12px; overflow-wrap:anywhere; }}
.b {{ display:flex; flex-wrap:wrap; gap:5px 6px; align-content:flex-start; }}
.b > div {{ margin:0 !important; font-size:13px !important; }}
</style></head><body>
<h1>{BADGE_PAGE_CAPTION} — {date.today().strftime('%d %b %Y')}</h1>
<div class="g">{rows}</div>
</body></html>"""


def capture_and_send_badge_page(browser, page):
    """Send the one-page summary. Never raises; returns True if it was captured."""
    badge_page = None
    try:
        data = collect_strategy_badges(page)
        if data is None:
            print("One-page summary: no strategy badges found -- skipping.")
            return False
        badge_page = browser.new_page(viewport={"width": BADGE_PAGE_WIDTHS[0], "height": 800},
                                      device_scale_factor=2)
        badge_page.set_content(build_badge_page_html(data))
        for width in BADGE_PAGE_WIDTHS:
            badge_page.set_viewport_size({"width": width, "height": 800})
            height = badge_page.evaluate("document.body.offsetHeight")
            if height <= width * BADGE_PAGE_MAX_ASPECT:
                break
        send_photo(badge_page.locator("body").screenshot(), BADGE_PAGE_CAPTION)
        return True
    except Exception as e:
        print(f"One-page summary failed: {e} -- skipping.")
        return False
    finally:
        if badge_page is not None:
            try:
                badge_page.close()
            except Exception:
                pass


def capture_and_send_external_top(browser, url, caption, settle_seconds=SCROLL_SETTLE_SECONDS,
                                    use_stealth=False, wait_text=None, max_attempts=2):
    try:
        if use_stealth:
            ext_page = browser.new_page(
                viewport={"width": VIEWPORT_WIDTH, "height": VIEWPORT_HEIGHT},
                user_agent=STEALTH_USER_AGENT,
                locale="en-US",
            )
            ext_page.add_init_script(STEALTH_INIT_SCRIPT)
        else:
            ext_page = browser.new_page(viewport={"width": VIEWPORT_WIDTH, "height": VIEWPORT_HEIGHT})

        ext_page.goto(url, wait_until="domcontentloaded", timeout=EXTRA_PAGE_LOAD_TIMEOUT)

        recaptcha_retries = 0
        while is_recaptcha_challenge(ext_page) and recaptcha_retries < 3:
            recaptcha_retries += 1
            print(f"reCAPTCHA challenge detected for '{caption}' "
                  f"(retry {recaptcha_retries}/3) -- reopening with stealth UA...")
            ext_page.close()
            time.sleep(8)
            ext_page = browser.new_page(
                viewport={"width": VIEWPORT_WIDTH, "height": VIEWPORT_HEIGHT},
                user_agent=STEALTH_USER_AGENT,
                locale="en-US",
            )
            ext_page.add_init_script(STEALTH_INIT_SCRIPT)
            ext_page.goto(url, wait_until="domcontentloaded", timeout=EXTRA_PAGE_LOAD_TIMEOUT)

        if is_recaptcha_challenge(ext_page):
            print(f"reCAPTCHA still blocking '{caption}' after {recaptcha_retries} retries -- "
                  f"sending the challenge page as a fallback anyway.")
            caption = f"{caption} (fallback -- reCAPTCHA blocked)"

        for attempt in range(1, max_attempts + 1):
            found = True
            if wait_text:
                found = False
                wait_start = time.monotonic()
                while time.monotonic() - wait_start < 20:
                    if find_text_anywhere(ext_page, wait_text) is not None:
                        found = True
                        break
                    time.sleep(1)

            if found or attempt == max_attempts:
                break

            print(f"'{wait_text}' not found on attempt {attempt} for '{caption}' -- reloading...")
            ext_page.reload(wait_until="domcontentloaded", timeout=EXTRA_PAGE_LOAD_TIMEOUT)

        time.sleep(settle_seconds)
        img_bytes = ext_page.screenshot()
        send_photo(img_bytes, caption)
        ext_page.close()
    except Exception as e:
        print(f"External screenshot failed for '{url}': {e} -- skipping.")


def _safe_fallback_screenshot(page, caption):
    """
    Best-effort screenshot of whatever is currently on screen, used when a
    TradingView step (login, chart load, nav click) fails or times out.
    Never raises -- worst case it just logs and sends nothing.
    """
    try:
        img_bytes = page.screenshot()
        send_photo(img_bytes, caption)
    except Exception as shot_err:
        print(f"Fallback screenshot ('{caption}') also failed: {shot_err}")

RECAPTCHA_MARKERS = ["I'm not a robot", "unusual traffic", "detected unusual traffic"]


def is_recaptcha_challenge(page):
    """
    Detect Google's reCAPTCHA 'unusual traffic' interstitial -- seen
    intermittently on Stockbee since it's hosted on Blogspot/Google and
    the check is IP/network-based, not per-request. Checks page content
    for known markers.
    """
    try:
        content = page.content()
        return any(marker in content for marker in RECAPTCHA_MARKERS)
    except Exception:
        return False
    
def tradingview_login(browser):
    """
    Logs into TradingView (email/password) and returns an authenticated page.
    Tries several ways of submitting the form and verifies after each one.
    Returns None on failure (never raises), after sending a fallback screenshot.
    """
    if not (TV_EMAIL and TV_PASSWORD):
        print("TradingView credentials not set -- skipping TradingView screenshot.")
        return None

    page = None
    try:
        page = browser.new_page(
            viewport={"width": VIEWPORT_WIDTH, "height": VIEWPORT_HEIGHT},
            user_agent=STEALTH_USER_AGENT,
            locale="en-US",
        )
        page.add_init_script(STEALTH_INIT_SCRIPT)
        page.goto("https://www.tradingview.com/accounts/signin/",
                  wait_until="domcontentloaded", timeout=TV_LOGIN_TIMEOUT_MS)

        # Reveal the email form only if it isn't already showing.
        user_input = page.locator('input[name="id_username"]')
        try:
            user_input.first.wait_for(state="visible", timeout=4000)
        except Exception:
            email_toggle = page.locator('button[name="Email"]')
            email_toggle.first.wait_for(state="visible", timeout=TV_LOGIN_TIMEOUT_MS)
            email_toggle.first.click()
            user_input.first.wait_for(state="visible", timeout=TV_LOGIN_TIMEOUT_MS)

        pwd_input = page.locator('input[name="id_password"]')
        pwd_input.first.wait_for(state="visible", timeout=TV_LOGIN_TIMEOUT_MS)

        user_input.first.fill(TV_EMAIL)
        pwd_input.first.fill(TV_PASSWORD)
        time.sleep(1)

        # Scope to the form that contains the password field so we never hit
        # some other "Log in"/"Sign in" element elsewhere on the page.
        form = page.locator('form:has(input[name="id_password"])')
        scope = form.first if form.count() > 0 else page
        btn = scope.get_by_role("button", name=LOGIN_BUTTON_RE).first

        def s_click():
            btn.wait_for(state="visible", timeout=8000)
            btn.click(timeout=8000)

        def s_force_click():
            btn.click(timeout=8000, force=True)

        def s_js_click():
            btn.evaluate("el => el.click()")

        def s_enter():
            pwd_input.first.click()
            pwd_input.first.press("Enter")

        def s_request_submit():
            pwd_input.first.evaluate(
                "el => { const f = el.closest('form'); "
                "if (f) { f.requestSubmit ? f.requestSubmit() : f.submit(); } }"
            )

        strategies = [
            ("normal click", s_click),
            ("force click", s_force_click),
            ("JS click", s_js_click),
            ("Enter key", s_enter),
            ("form.requestSubmit", s_request_submit),
        ]

        for name, action in strategies:
            try:
                print(f"TradingView login: trying {name}...")
                action()
            except Exception as e:
                print(f"TradingView login: {name} raised: {e}")
                continue

            if _tv_wait_login_done(page, 12):
                print(f"TradingView login succeeded via {name}.")
                time.sleep(3)
                return page
            print(f"TradingView login: {name} did not complete login -- trying next.")

        # Log any on-page error (wrong password, captcha, too many attempts...)
        try:
            err = page.locator('[class*="error"], [role="alert"]')
            if err.count() > 0:
                print("TradingView page message:", err.first.inner_text()[:300])
            if page.locator('iframe[src*="recaptcha"], iframe[title*="reCAPTCHA"]').count() > 0:
                print("TradingView is showing a reCAPTCHA -- headless login is being challenged.")
        except Exception:
            pass

        raise RuntimeError("all submit strategies tried, still on sign-in page")

    except Exception as e:
        print(f"TradingView login failed: {e} -- capturing whatever is on screen instead of skipping.")
        if page is not None:
            _safe_fallback_screenshot(page, "TradingView Chart (fallback -- login issue)")
            try:
                page.close()
            except Exception:
                pass
        return None


def capture_and_send_tradingview(browser):
    """
    Logs into TradingView and sends one screenshot of a chart. If
    TV_CHART_URL is set, goes straight there. If not, falls back to
    clicking the 'Products' tab in the top nav (which lands directly on
    a chart). Fully self-contained and non-fatal -- any failure now falls
    back to screenshotting whatever is currently on screen rather than
    skipping the photo entirely.
    """
    page = tradingview_login(browser)
    if page is None:
        return

    try:
        if TV_CHART_URL:
            page.goto(TV_CHART_URL, wait_until="domcontentloaded", timeout=EXTRA_PAGE_LOAD_TIMEOUT)
        else:
            print("TRADINGVIEW_CHART_URL not set -- trying 'Products' nav click instead...")
            try:
                products = page.get_by_text("Products", exact=False)
                if products.count() == 0 or not products.first.is_visible():
                    print("Could not find 'Products' tab -- capturing current page instead of skipping.")
                    _safe_fallback_screenshot(page, "TradingView Chart (fallback -- 'Products' tab not found)")
                    page.close()
                    return
                products.first.click()
                page.wait_for_load_state("domcontentloaded", timeout=EXTRA_PAGE_LOAD_TIMEOUT)
            except Exception as e:
                print(f"Could not click 'Products': {e} -- capturing current page instead of skipping.")
                _safe_fallback_screenshot(page, "TradingView Chart (fallback -- nav click failed)")
                try:
                    page.close()
                except Exception:
                    pass
                return

        time.sleep(TV_CHART_SETTLE_SECONDS)
        img_bytes = page.screenshot()
        send_photo(img_bytes, "TradingView Chart")
        page.close()
    except Exception as e:
        print(f"TradingView chart screenshot failed: {e} -- capturing current page as a fallback.")
        _safe_fallback_screenshot(page, "TradingView Chart (fallback -- error during load)")
        try:
            page.close()
        except Exception:
            pass


def _polymarket_usable(market):
    """Open, not about to end, and not as good as decided."""
    try:
        end = datetime.fromisoformat(market["endDate"].replace("Z", "+00:00"))
        chance = float(json.loads(market["outcomePrices"])[0])
    except (KeyError, TypeError, ValueError, IndexError, AttributeError):
        return False
    low, high = POLYMARKET_CHANCE_RANGE
    return bool(market.get("active") and not market.get("closed") and low <= chance <= high
                and end - datetime.now(timezone.utc) >= timedelta(days=POLYMARKET_MIN_DAYS_LEFT))


def _pick_polymarket_market():
    """(slug, question) of the most traded usable market, see POLYMARKET_TOPICS."""
    events = {}
    for tag in POLYMARKET_TAGS:
        try:
            resp = requests.get("https://gamma-api.polymarket.com/events", timeout=20,
                                params={"tag_slug": tag, "active": "true", "closed": "false",
                                        "order": "volume1wk", "ascending": "false", "limit": 100})
            resp.raise_for_status()
            events.update((e["slug"], e) for e in resp.json())
        except Exception as e:
            print(f"Polymarket lookup of '{tag}' failed: {e}")
    for topic in POLYMARKET_TOPICS:
        markets = [m for e in events.values() if topic.search(e.get("title") or "")
                   for m in e.get("markets") or [] if _polymarket_usable(m)]
        if markets:
            best = max(markets, key=lambda m: float(m.get("volume1wk") or 0))
            print(f"Polymarket: picked '{best['question']}' ({best['slug']})")
            return best["slug"], best["question"]
    print("Polymarket: no matching market found -- using the fallback.")
    return POLYMARKET_FALLBACK


def capture_and_send_polymarket(browser):
    """
    Screenshot Polymarket's official embed card (title, % chance, price
    chart, volume) for the picked market and send it as its own photo.
    The embed has no login/bot wall, unlike polymarket.com itself.
    """
    page, question = None, "stock market topic"
    try:
        slug, question = _pick_polymarket_market()
        url = (f"https://embed.polymarket.com/market.html?market={slug}"
               f"&features=volume,chart&theme=light")
        page = browser.new_page(viewport={"width": 600, "height": 500},
                                device_scale_factor=3)
        page.goto(url, wait_until="networkidle", timeout=EXTRA_PAGE_LOAD_TIMEOUT)
        card = page.locator("div.rounded-2xl").first
        card.wait_for(state="visible", timeout=20000)
        time.sleep(POLYMARKET_SETTLE_SECONDS)  # let the chart line draw
        img_bytes = card.screenshot()
        send_photo(img_bytes, f"Polymarket: {question}")
    except Exception as e:
        print(f"Polymarket screenshot failed: {e} -- capturing current page as a fallback.")
        if page is not None:
            _safe_fallback_screenshot(page, f"Polymarket: {question} (fallback)")
    finally:
        if page is not None:
            try:
                page.close()
            except Exception:
                pass


SLOW_PAGE_MARKERS = [
    "taking longer than normal",
    "Check back in a minute or two",
    "This app has gone to sleep",
    "app is in the oven",
    "Oh no.",
]

# The top-of-page header that only exists once the app has rendered real data.
TOP_READY_KEYWORD = "DAILY ("

APP_LOAD_ATTEMPTS = 5
APP_HEALTHY_TIMEOUT_SECONDS = 150


def page_has_slow_marker(page):
    """True if Streamlit Cloud is showing its 'taking longer than normal' (or similar) screen."""
    try:
        body = page.inner_text("body", timeout=5000)
        low = body.lower()
        return any(m.lower() in low for m in SLOW_PAGE_MARKERS)
    except Exception:
        return False


def app_is_healthy(page):
    """Real app is up: sidebar rendered and no Streamlit-Cloud 'slow/asleep' screen."""
    if page_has_slow_marker(page):
        return False
    try:
        sidebar = page.locator('[data-testid="stSidebar"]')
        return sidebar.count() > 0 and sidebar.first.is_visible()
    except Exception:
        return False


def load_app_with_retries(page, attempts=APP_LOAD_ATTEMPTS):
    """
    Open the app and make sure the REAL app (not the 'Hmm... taking longer
    than normal' screen) is showing. If not, wake it / reload / re-navigate
    and try again, up to `attempts` times, within the global deadline.
    """
    for attempt in range(1, attempts + 1):
        if deadline.expired():
            return False
        print(f"Loading app (attempt {attempt}/{attempts}) ...")
        try:
            if attempt == 1:
                page.goto(APP_URL, wait_until="domcontentloaded", timeout=60000)
            else:
                # Fresh navigation (cache-busting) is more reliable than reload
                # when Streamlit Cloud got stuck on its slow-start screen.
                sep = "&" if "?" in APP_URL else "?"
                page.goto(f"{APP_URL}{sep}_r={int(time.time())}",
                          wait_until="domcontentloaded", timeout=60000)
        except Exception as e:
            print(f"goto failed on attempt {attempt}: {e}")
            time.sleep(5)
            continue

        time.sleep(5)
        if try_wake_app(page):
            print("Clicked wake-up prompt, app should now start booting...")
            time.sleep(5)

        start = time.monotonic()
        budget = min(APP_HEALTHY_TIMEOUT_SECONDS, max(20, deadline.remaining() - 60))
        while time.monotonic() - start < budget:
            if app_is_healthy(page):
                print(f"App healthy after {time.monotonic() - start:.0f}s.")
                return True
            try_wake_app(page)
            time.sleep(3)
        # Only reload when the slow/asleep screen is POSITIVELY detected.
        # If it's simply a long-running app (no slow marker), reloading would
        # restart its computation and waste time -- so keep this session.
        if not page_has_slow_marker(page):
            print(f"No slow/asleep screen after {budget:.0f}s -- app is just still computing; "
                  f"keeping this session instead of reloading.")
            return True
        print(f"Slow/asleep screen still showing after {budget:.0f}s -- retrying.")
    print("App never became healthy -- proceeding anyway.")
    return False


def top_of_page_has_data(page):
    return find_text_anywhere(page, TOP_READY_KEYWORD) is not None and not page_has_slow_marker(page)


def run():
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page(viewport={"width": VIEWPORT_WIDTH, "height": VIEWPORT_HEIGHT})

        print(f"Opening {APP_URL} ...")
        load_app_with_retries(page)

        hide_fixed_chrome(page)

        # Wait for the "stop" widget (next to "Fork") to appear at least
        # once -- this is the ONLY readiness signal we use now.
        wait_for_running_widget_to_appear(
            page, min(RUNNING_WIDGET_APPEAR_TIMEOUT, max(10, deadline.remaining() // 4))
        )

        # ...then wait for it to disappear again -- that's what confirms the
        # app has fully finished computing/rendering.
        finish_budget = min(FINISH_TIMEOUT_SECONDS, max(30, deadline.remaining() - 60))
        wait_for_app_to_finish(page, finish_budget)

        # One more short settle so any final chart/JS rendering (Plotly,
        # custom components) catches up right after the widget clears.
        time.sleep(5)

        # Extra safety net: the "stop" widget clearing doesn't guarantee every
        # section has actually streamed into the DOM yet. Wait until the last
        # section keyword (Quant Sentiment) is found anywhere on the page --
        # ONLY then do we consider the page fully loaded and start capturing.
        full_load_budget = min(FULL_LOAD_TIMEOUT_SECONDS, max(30, deadline.remaining() - 60))
        wait_for_full_content_loaded(page, full_load_budget)

        hide_fixed_chrome(page)  # re-apply in case a rerun reset it
        sidebar_right = get_sidebar_right_edge(page)
        print(f"Sidebar right edge detected at x={sidebar_right}px")

        # Guarantee the top of the page shows real data: if the slow/asleep
        # screen is showing or the header never rendered, reload and re-wait.
        for fix_try in range(1, 4):
            if top_of_page_has_data(page) or deadline.remaining() < 120:
                break
            print(f"Top-of-page data missing (fix attempt {fix_try}/3) -- reloading app...")
            if load_app_with_retries(page, attempts=2):
                wait_for_running_widget_to_appear(page, 20)
                wait_for_app_to_finish(page, min(FINISH_TIMEOUT_SECONDS, max(30, deadline.remaining() - 60)))
                wait_for_full_content_loaded(page, min(FULL_LOAD_TIMEOUT_SECONDS, max(30, deadline.remaining() - 60)))
                hide_fixed_chrome(page)
                sidebar_right = get_sidebar_right_edge(page)

        # 1. Always capture the very top of the page first
        if not deadline.expired():
            capture_and_send_top(page, sidebar_right)
        else:
            print("Deadline already reached before first capture -- aborting.")
            browser.close()
            return

        # 2. Walk through each section keyword in order, screenshot + send individually
        captured_ok = set()
        for keyword in SECTION_KEYWORDS:
            if deadline.expired():
                print("Global 10-minute cutoff reached -- stopping further captures.")
                break
            n_before = len(ALL_SCREENSHOT_BYTES)
            capture_and_send_section(page, sidebar_right, keyword)
            if len(ALL_SCREENSHOT_BYTES) > n_before:
                captured_ok.add(keyword)

        # 2b. Extra photo: all strategies' ticker badges on one page. Takes a
        #     few seconds, so it is sent even if the cutoff was just reached.
        badge_page_ok = capture_and_send_badge_page(browser, page)

        # 2c. Copy the loaded page as one scrollable HTML file (sent after the PDF).
        page_html = capture_page_html(page)

        # 3. After all Streamlit sections are done, walk through each extra
        #    external site IN ORDER, screenshotting its landing view and
        #    sending it as its own photo.
        for url, caption, settle_seconds, use_stealth, wait_text in EXTRA_SCREENSHOTS:
            if deadline.expired():
                print("Global cutoff reached -- stopping further external site captures.")
                break
            n_before = len(ALL_SCREENSHOT_BYTES)
            capture_and_send_external_top(browser, url, caption, settle_seconds, use_stealth, wait_text)
            if len(ALL_SCREENSHOT_BYTES) > n_before:
                captured_ok.add(caption)

        failed = [k for k in SECTION_KEYWORDS if k not in captured_ok] + \
                 [e[1] for e in EXTRA_SCREENSHOTS if e[1] not in captured_ok]
        if not badge_page_ok:
            failed.append(BADGE_PAGE_CAPTION)
        if not page_html:
            failed.append(HTML_COPY_NAME)

        if not deadline.expired():
            capture_and_send_tradingview(browser)
        else:
            print("Global cutoff reached -- skipping TradingView screenshot.")

        # Last screenshot: Polymarket stock market topic. Small and fast, so
        # only skip it if we're truly out of time.
        if deadline.remaining() > 30:
            capture_and_send_polymarket(browser)
        else:
            print("Global cutoff reached -- skipping Polymarket screenshot.")

        browser.close()

    build_and_send_consolidated_pdf()
    send_page_html(page_html)

    status_lines = []
    if failed:
        status_lines.append(f"⚠️ {len(failed)} screenshot(s) failed: {', '.join(failed)}")
    if FAILED_SENDS:
        status_lines.append(f"⚠️ {len(FAILED_SENDS)} captured but not sent to Telegram: "
                            f"{', '.join(FAILED_SENDS)}")
    if status_lines:
        status = "\n".join(status_lines)
        telegram_post("sendMessage", "status message", 30,
                      data={"chat_id": CHAT_ID, "text": status[:4096]})
        print(status)

    print("Done.")


def main():
    try:
        run()
    except Exception:
        print("FATAL ERROR -- run() raised an exception. Full traceback below:")
        traceback.print_exc()


if __name__ == "__main__":
    main()
