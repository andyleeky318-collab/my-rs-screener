"""Fetch the latest "Portfolio MM/DD $AAA $BBB ..." post of one X account and save its tickers for the app's bottom badge row.

Runs in GitHub Actions (.github/workflows/feed_fetch.yml). X shows nothing to logged-out readers, so it uses a saved X session:
two cookies copied from a browser where you are signed in to X (see the workflow file for how to get them), passed as secrets:
    X_AUTH_TOKEN   the auth_token cookie
    X_CT0          the ct0 cookie
and a GitHub token that can write the private data repo (the same kind of token app.py uses as GITHUB_TOKEN):
    DATA_REPO_TOKEN
Optional: FEED_USER (default oratnek_ill), DATA_REPO (default andyleeky318-collab/trading-data), DATA_BRANCH (default main).
Output, written to the data repo through the GitHub API (nothing is committed to this repo):
    holdings_feed_history/latest.json                      the newest post (app.py reads this)
    holdings_feed_history/holdings_YYYY-MM-DD.json         one file per post date, like the other *_history folders

The date after "Portfolio" can be any day: the newest matching post wins (by status id), even if it is a few days old.
Tickers are taken from the first line with $ after "Portfolio MM/DD" (the holdings line), not from $ mentions in the comment.
On any failure (expired cookie, no posts) it exits with an error and leaves the saved file unchanged.
The cookie values are never printed.

Local test:  set X_AUTH_TOKEN / X_CT0 in the environment, then  py -3 feed_fetch.py --dry-run  (prints, writes nothing;
add --headed to watch).
"""
import datetime as dt
import json
import os
import re
import sys

import base64

import requests

FOLDER = "holdings_feed_history"

POST_RE = re.compile(r"\bPortfolio\s+(\d{1,2}/\d{1,2})\b", re.I)
TICKER_RE = re.compile(r"\$([A-Z][A-Z0-9]{0,5}(?:\.[A-Z])?)\b")
UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) "
      "Chrome/131.0.0.0 Safari/537.36")

# works with and without X's data-testid attributes
JS_POSTS = r"""() => [...document.querySelectorAll('article')].map(a => {
  const t = a.querySelector('div[data-testid="tweetText"]') || a.querySelector('[lang]');
  const ln = [...a.querySelectorAll('a[href*="/status/"]')].find(x => /^\/[^/]+\/status\/\d+$/.test(x.getAttribute('href')));
  const h = ln ? ln.getAttribute('href') : '';
  return {text: t ? t.innerText : '', author: h.split('/')[1] || '', id: (h.match(/status\/(\d+)/) || [,''])[1],
          url: h ? 'https://x.com' + h : ''};
})"""


def id_time(status_id):
    """X status ids carry their creation time (ms since 1288834974657, in the bits above 22)."""
    ms = (int(status_id) >> 22) + 1288834974657
    return dt.datetime.fromtimestamp(ms / 1000, dt.timezone.utc).isoformat(timespec="seconds")


def parse(posts, user):
    """Newest post by `user` (largest status id) whose text has 'Portfolio MM/DD' and at least one $TICKER."""
    best = None
    for p in posts:
        if p.get("author", "").lower() != user.lower() or not p.get("id"):
            continue
        m = POST_RE.search(p.get("text", ""))
        if not m:
            continue
        line = next((ln for ln in p["text"][m.end():].splitlines() if "$" in ln), "")
        tickers = []
        for t in TICKER_RE.findall(line):
            if t not in tickers:
                tickers.append(t)
        if tickers and (best is None or int(p["id"]) > int(best["id"])):
            best = {"user": user, "label": m.group(1), "tickers": tickers, "posted_at": id_time(p["id"]),
                    "url": p["url"], "id": p["id"]}
    return best


def fetch(user, auth_token, ct0, headed=False):
    from playwright.sync_api import sync_playwright
    url = f"https://x.com/search?q=from%3A{user}%20Portfolio&f=live&src=typed_query"
    with sync_playwright() as pw:
        browser = pw.chromium.launch(headless=not headed)
        try:
            ctx = browser.new_context(user_agent=UA, viewport={"width": 1200, "height": 1600}, locale="en-US")
            ctx.add_cookies([
                {"name": "auth_token", "value": auth_token, "domain": ".x.com", "path": "/", "secure": True, "httpOnly": True},
                {"name": "ct0", "value": ct0, "domain": ".x.com", "path": "/", "secure": True},
            ])
            page = ctx.new_page()
            page.goto(url, wait_until="domcontentloaded", timeout=60000)
            if "/login" in page.url or "/i/flow" in page.url or "/logout" in page.url:
                raise SystemExit("X sent the run to the login page: the X_AUTH_TOKEN / X_CT0 cookies have expired. Copy new ones.")
            try:
                page.wait_for_selector('article a[href*="/status/"]', timeout=30000)
            except Exception:
                raise SystemExit("No posts loaded (cookies expired or wrong, X rate limit, or no matching post).")
            posts = []
            for _ in range(4):                          # the first screen is normally enough
                posts += page.evaluate(JS_POSTS)
                hit = parse(posts, user)
                if hit:
                    return hit
                page.mouse.wheel(0, 2500)
                page.wait_for_timeout(1500)
            return parse(posts, user)
        finally:
            browser.close()


def gh_put(repo, branch, token, path, data, message):
    """Create / update one JSON file in the data repo; returns 'same' when the file already has these values."""
    h = {"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json"}
    url = f"https://api.github.com/repos/{repo}/contents/{path}"
    r = requests.get(url, headers=h, params={"ref": branch}, timeout=20)
    sha = None
    if r.status_code == 200:
        sha = r.json()["sha"]
        old = json.loads(base64.b64decode(r.json()["content"]).decode())
        if old.get("id") == data["id"] and old.get("tickers") == data["tickers"]:
            return "same"
    elif r.status_code != 404:
        raise SystemExit(f"Could not read {repo}/{path}: HTTP {r.status_code} (check DATA_REPO_TOKEN's access).")
    body = {"message": message, "branch": branch,
            "content": base64.b64encode((json.dumps(data, indent=1) + "\n").encode()).decode()}
    if sha:
        body["sha"] = sha
    r = requests.put(url, headers=h, json=body, timeout=20)
    if r.status_code not in (200, 201):
        raise SystemExit(f"Could not write {repo}/{path}: HTTP {r.status_code} (the token needs Contents: read and write).")
    return "written"


def main():
    user = (os.environ.get("FEED_USER") or "oratnek_ill").lstrip("@")
    auth, ct0 = os.environ.get("X_AUTH_TOKEN", "").strip(), os.environ.get("X_CT0", "").strip()
    if not auth or not ct0:
        raise SystemExit("Set the X_AUTH_TOKEN and X_CT0 secrets (or environment variables).")
    dry = "--dry-run" in sys.argv
    token = os.environ.get("DATA_REPO_TOKEN", "").strip()
    if not dry and not token:
        raise SystemExit("Set the DATA_REPO_TOKEN secret (a token that can write the data repo).")
    repo = os.environ.get("DATA_REPO") or "andyleeky318-collab/trading-data"
    branch = os.environ.get("DATA_BRANCH") or "main"
    hit = fetch(user, auth, ct0, headed="--headed" in sys.argv)
    if not hit:
        raise SystemExit(f"No 'Portfolio MM/DD $TICKER' post found for @{user}.")
    print(f"@{user} Portfolio {hit['label']}: {' '.join('$' + t for t in hit['tickers'])}  (posted {hit['posted_at']})")
    if dry:
        print("--dry-run: nothing written.")
        return
    hit["fetched_at"] = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
    day = hit["posted_at"][:10]
    msg = f"Holdings feed snapshot {day}"
    for path in (f"{FOLDER}/latest.json", f"{FOLDER}/holdings_{day}.json"):
        print(path, gh_put(repo, branch, token, path, hit, msg))


if __name__ == "__main__":
    main()
