from __future__ import annotations
# coding: utf-8
# bot.py — Actualités et édition boursière Equinoxes stratégies


# =========================
# Dépendances   (requirements)
# =========================
# python -m pip install -r requirements.txt (inclure matplotlib>=3.8)

import os, re, json
from datetime import date, datetime, timezone, timedelta
from pathlib import Path
from difflib import SequenceMatcher



# =======================
# Chargement configuration
# =======================
def load_news_config():
    global CFG, BELIEFS, THRESH, MAX_PER_FEED, SOURCES, SOCIAL, POSTING
    global HISTORY_FILE, HISTORY_DAYS, TOP_K_SAMPLE, DIVERSITY_PENALTY
    global SIM_TITLE_THRESH, RECENCY_HALF_LIFE_D
    global requests, feedparser, BeautifulSoup, Client, models
    import requests, feedparser
    from bs4 import BeautifulSoup
    from atproto import Client, models
    with Path(__file__).with_name("config.json").open(encoding="utf-8") as config:
        CFG = json.load(config)

    BELIEFS = CFG["belief_weights"]
    THRESH = CFG["score_threshold"]
    MAX_PER_FEED = CFG.get("max_items_per_feed", 12)
    SOURCES = CFG["sources"]
    SOCIAL = CFG.get("social_rules", {})
    POSTING = CFG.get("posting", {})

    # ---- Nouvelles clés (avec défauts sûrs)
    HISTORY_FILE = CFG.get("history_file", "history.json")
    HISTORY_DAYS = int(CFG.get("history_days", 10))
    TOP_K_SAMPLE = int(CFG.get("top_k_sample", 5))
    DIVERSITY_PENALTY = float(CFG.get("diversity_penalty", 0.12))
    SIM_TITLE_THRESH = float(CFG.get("sim_title_thresh", 0.78))
    RECENCY_HALF_LIFE_D = float(CFG.get("recency_half_life_days", 5))

# ===============
# Hugging Face API
# ===============
HF_URL = "https://api-inference.huggingface.co/models/mistralai/Mistral-7B-Instruct-v0.3"
TRANS_URL = "https://api-inference.huggingface.co/models/Helsinki-NLP/opus-mt-en-fr"
HF_HEADERS = {"Authorization": f"Bearer {os.environ.get('HF_TOKEN', '')}"}

# =============
# Utilitaires
# =============
def clean_html(s: str) -> str:
    return BeautifulSoup(s or "", "html.parser").get_text(" ", strip=True)

def strip_boilerplate(txt: str) -> str:
    if not txt:
        return ""
    txt = re.sub(r"The post .*? appeared first on .*?$", "", txt, flags=re.IGNORECASE | re.DOTALL)
    txt = re.sub(r"(\?|&)(utm_[^=]+|fbclid)=[^&\s]+", "", txt)
    return txt.strip()

def score(text: str) -> int:
    t = (text or "").lower()
    return sum(w for k, w in BELIEFS.items() if k in t)

# ============
# Historique
# ============
def load_history():
    try:
        with open(HISTORY_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception:
        data = []
    cutoff = datetime.now(timezone.utc) - timedelta(days=HISTORY_DAYS)
    out = []
    for it in data:
        try:
            ts = datetime.fromisoformat(it["ts"])
            if ts.tzinfo is None:
                ts = ts.replace(tzinfo=timezone.utc)
            if ts >= cutoff:
                out.append(it)
        except Exception:
            pass
    return out

def save_history(items):
    try:
        with open(HISTORY_FILE, "w", encoding="utf-8") as f:
            json.dump(items, f, ensure_ascii=False, indent=2)
    except Exception:
        pass

def remember_post(link: str, title: str):
    now = datetime.now(timezone.utc)
    hist = load_history()
    hist.append({"link": link, "title": title, "ts": now.isoformat()})

    seen = set()
    dedup = []
    for it in reversed(hist):  # garde la version la plus récente
        key = (it.get("link") or "").strip() or (it.get("title") or "").strip().lower()
        if key in seen:
            continue
        seen.add(key)
        dedup.append(it)
    hist = list(reversed(dedup))

    # ---- purge par ancienneté ----
    cutoff = now - timedelta(days=HISTORY_DAYS)
    def fresh(it):
        try:
            dt = datetime.fromisoformat(it["ts"])
            if dt.tzinfo is None: dt = dt.replace(tzinfo=timezone.utc)
            return dt >= cutoff
        except Exception:
            return False
    hist = [it for it in hist if fresh(it)]

    # ---- cap de sécurité ----
    MAX_ROWS = 5000
    if len(hist) > MAX_ROWS:
        hist = hist[-MAX_ROWS:]

    save_history(hist)

def get_domain(url: str) -> str:
    try:
        return re.sub(r"^www\.", "", requests.utils.urlparse(url).netloc.lower())
    except Exception:
        return ""

# ==============
# Parsing feeds
# ==============
def _entry_dt(e) -> datetime:
    for k in ("published_parsed", "updated_parsed"):
        dtp = getattr(e, k, None)
        if dtp:
            try:
                return datetime(*dtp[:6], tzinfo=timezone.utc)
            except Exception:
                pass
    # Si pas de date, considère vieux (pénalise)
    return datetime.now(timezone.utc) - timedelta(days=365)

def _title_sim(a: str, b: str) -> float:
    na = re.sub(r"\W+", " ", (a or "").lower()).strip()
    nb = re.sub(r"\W+", " ", (b or "").lower()).strip()
    if not na or not nb:
        return 0.0
    return SequenceMatcher(None, na, nb).ratio()

def pick_best_item():
    """Sélection diversité + fraîcheur + filtre anti-redite."""
    import math, random

    hist = load_history()
    hist_links = {(h.get("link") or "").strip() for h in hist}
    hist_titles = [h.get("title", "") for h in hist]

    domain_recent_counts = {}
    for h in hist:
        d = get_domain(h.get("link", ""))
        if not d:
            continue
        domain_recent_counts[d] = domain_recent_counts.get(d, 0) + 1

    items_all = []
    now = datetime.now(timezone.utc)

    for url in SOURCES:
        feed = feedparser.parse(url)
        for e in feed.entries[:MAX_PER_FEED]:
            title = getattr(e, "title", "") or ""
            summary_raw = clean_html(getattr(e, "summary", ""))
            summary = strip_boilerplate(summary_raw)
            link = getattr(e, "link", "") or ""
            if not title and not summary:
                continue

            # Exclusions (déjà posté / titres trop proches)
            if link and link in hist_links:
                continue
            if any(_title_sim(title, ht) >= SIM_TITLE_THRESH for ht in hist_titles if ht):
                continue

            s_base = score(f"{title} {summary}")
            dt = _entry_dt(e)
            age_days = max(0.0, (now - dt).total_seconds() / 86400.0)
            rec_boost = 1.0 * (2 ** (-age_days / max(RECENCY_HALF_LIFE_D, 0.1)))
            dom = get_domain(link)
            diversity_pen = DIVERSITY_PENALTY * domain_recent_counts.get(dom, 0)
            combined = s_base + 3.0 * rec_boost - diversity_pen

            items_all.append({
                "score": combined,
                "base": s_base,
                "rec": rec_boost,
                "pen": diversity_pen,
                "title": title,
                "summary": summary,
                "link": link,
                "dt": dt,
                "domain": dom,
            })

    if not items_all:
        return None

    # Tri + échantillonnage pondéré dans le Top-K
    items_all.sort(key=lambda x: (x["score"], x["dt"]), reverse=True)
    top = items_all[:max(1, TOP_K_SAMPLE)]
    m = max(it["score"] for it in top)
    weights = [math.exp((it["score"] - m) / 2.0) for it in top]  # température 2.0
    tot = sum(weights) or 1.0
    r = random.random() * tot
    acc = 0.0
    pick = top[0]
    for it, w in zip(top, weights):
        acc += w
        if r <= acc:
            pick = it
            break

    if pick["base"] < THRESH:
        return None
    return (pick["score"], pick["title"], pick["summary"], pick["link"])

# ======================
# Récup du texte article
# ======================
def fetch_article_text(url: str) -> str:
    if not url:
        return ""
    try:
        r = requests.get(url, timeout=15, headers={"User-Agent": "Mozilla/5.0"})
        r.raise_for_status()
        soup = BeautifulSoup(r.text, "html.parser")
        for tag in soup(["script", "style", "nav", "footer", "header", "aside"]):
            tag.decompose()
        ps = [p.get_text(" ", strip=True) for p in soup.find_all("p")]
        text = " ".join(ps)
        return text[:8000]
    except Exception:
        return ""

def build_context(title: str, summary: str, link: str) -> tuple[str, str]:
    article = fetch_article_text(link)
    base = f"{title}. {summary}".strip()
    ctx = (base + ("\n\n" + article if article else "")).strip()
    ctx = ctx[:4000] if ctx else base[:1000]
    return ctx, article

# ============================
# Extractive fallback & outils
# ============================
def extractive_fallback(text: str, k=5):
    sents = re.split(r"(?<=[.!?])\s+", text or "")
    scored = []
    for s in sents:
        sl = s.strip()
        if 40 <= len(sl) <= 240:
            scored.append((score(sl) + min(len(sl)//60, 3), sl))
    scored.sort(key=lambda x: x[0], reverse=True)
    out = [s for _, s in scored[:k]]
    if not out:
        out = [(text or "")[:200] or "Point clé à surveiller."]
    return out

# ---- Détection FR/EN + traduction secours
def is_likely_english(txt: str) -> bool:
    if not txt:
        return False
    en_markers = re.findall(r"\b(the|and|of|to|in|for|with|on|from|by|is|are|this|that|it|as)\b", txt.lower())
    return len(en_markers) >= 3

def translate_to_fr(text: str) -> str:
    try:
        r = requests.post(TRANS_URL, headers=HF_HEADERS, json={"inputs": text[:4000]}, timeout=45)
        data = r.json()
        if isinstance(data, list) and data and "translation_text" in data[0]:
            return data[0]["translation_text"].strip()
    except Exception:
        pass
    return text

# ---- Anti-copie & dédup ----
def too_similar(a: str, b: str, thresh=0.82):
    na = re.sub(r"\W+", " ", (a or "").lower()).strip()
    nb = re.sub(r"\W+", " ", (b or "").lower()).strip()
    if not na or not nb:
        return False
    return SequenceMatcher(None, na, nb).ratio() >= thresh

def filter_copies(lines: list[str], source_head: str) -> list[str]:
    kept = []
    for l in lines:
        if too_similar(l, source_head):
            continue
        kept.append(l)
    return kept

def dedupe_lines(lines: list[str]) -> list[str]:
    out, seen = [], set()
    for l in lines:
        norm = re.sub(r"[\W_]+", " ", l.lower()).strip()
        norm = re.sub(r"\s+", " ", norm)
        if norm in seen or not norm:
            continue
        seen.add(norm)
        out.append(l)
    return out

# -------- Extraction de signaux (acteurs / chiffres / dates) ----------
MONTHS = r"(janv\.?|févr\.?|mars|avr\.?|mai|juin|juil\.?|août|sept\.?|oct\.?|nov\.?|déc\.?|january|february|march|april|may|june|july|august|september|october|november|december)"
YEAR = r"(20\d{2}|19\d{2})"
PCT = r"\b\d{1,3}(?:[.,]\d+)?\s?%\b"
MONEY = r"(?:\$|€)\s?\d{1,3}(?:[.,]\d{3})*(?:[.,]\d+)?\s?(?:bn|billion|milliard|milliards|m|million|millions|k)?"
PLAIN_NUM = r"\b\d{2,4}(?:[.,]\d+)?\b"

def extract_actors(text: str, max_items=6):
    cand = re.findall(r"\b([A-Z][a-zA-Z0-9&\-]+(?:\s+[A-Z][a-zA-Z0-9&\-]+){0,3})\b", text or "")
    bad = {"The","This","That","And","For","With","From","By","In","On","Of","At","An","A","To","As","It","Its","We","He","She"}
    out, seen = [], set()
    for c in cand:
        if any(w in bad for w in c.split()):
            continue
        key = c.strip()
        if len(key) < 3:
            continue
        knorm = key.lower()
        if knorm in seen:
            continue
        seen.add(knorm)
        out.append(key)
        if len(out) >= max_items:
            break
    return out

def extract_signals(text: str) -> dict:
    if not text:
        return {"actors": [], "numbers": [], "dates": []}
    actors = extract_actors(text)
    nums = set(re.findall(MONEY, text, flags=re.IGNORECASE)) | set(re.findall(PCT, text))
    if len(nums) < 3:
        nums |= set(re.findall(PLAIN_NUM, text))
    dates = set(re.findall(MONTHS + r"\s+" + YEAR, text, flags=re.IGNORECASE))
    years = set(re.findall(r"\b" + YEAR + r"\b", text))
    numbers = [n.strip() for n in list(nums) if n.strip()][:6]
    dates_fmt = []
    for d in list(dates):
        if isinstance(d, tuple):
            dates_fmt.append(" ".join(d).strip())
        else:
            dates_fmt.append(str(d).strip())
    dates_fmt += [y for y in list(years) if y not in dates_fmt]
    dates_fmt = dates_fmt[:6]
    return {"actors": actors[:6], "numbers": numbers, "dates": dates_fmt}

def make_fact_hints(signals: dict) -> str:
    if not signals:
        return ""
    parts = []
    if signals.get("actors"):
        parts.append("Acteurs: " + ", ".join(signals["actors"][:4]))
    if signals.get("numbers"):
        parts.append("Chiffres: " + ", ".join(signals["numbers"][:4]))
    if signals.get("dates"):
        parts.append("Échéances: " + ", ".join(signals["dates"][:4]))
    txt = " ; ".join(parts)
    return (txt[:300] + "…") if len(txt) > 300 else txt

# =================
# Résumé en français
# =================
def _gen_bullets(context: str, fact_hints: str, strict: bool) -> list[str]:
    header = (
        "Tu écris UNIQUEMENT en FRANÇAIS. Produis 4 à 5 puces courtes (≤ ~25 mots), "
        "ton posé, analytique, optimisme mesuré, orienté IA / spatial / innovation. "
        "Privilégie chiffres, acteurs, échéances si disponibles. Varie les tournures. "
        "N'énonce PAS deux fois la même idée. INTERDIT: reprendre mot à mot la phrase d'ouverture; reformule."
    )
    if strict:
        header += " Interdiction d'utiliser toute séquence de ≥6 mots consécutifs issue du texte source."

    prompt = (
        header + "\nStructure :\n- Fait marquant\n- Pourquoi c’est important\n- Implications (marché/technos)\n"
        "- Risque / point de vigilance\n- Prochaine étape / à surveiller\n\n"
        f"Faits détectés (à intégrer si pertinents): {fact_hints}\n\n"
        f"{context[:4000]}"
    )
    params = {
        "max_new_tokens": 260,
        "temperature": 0.8 if strict else 0.7,
        "top_p": 0.9,
        "repetition_penalty": 1.18 if strict else 1.12,
        "do_sample": True,
        "no_repeat_ngram_size": 5
    }
    try:
        r = requests.post(HF_URL, headers=HF_HEADERS,
                          json={"inputs": prompt, "parameters": params, "options": {"wait_for_model": True}},
                          timeout=90)
        r.raise_for_status()
        data = r.json()
        out = data[0]["generated_text"] if isinstance(data, list) and data and "generated_text" in data[0] else ""
    except Exception:
        out = ""
    raw = [l.strip(" -*•\t") for l in re.split(r"\n+", (out or "").strip()) if l.strip()]
    return raw

def summarize_5_lines(context: str, fact_hints: str) -> str:
    head = (context or "")[:400]
    raw_lines = _gen_bullets(context, fact_hints, strict=False)
    lines = dedupe_lines(raw_lines)
    lines = filter_copies(lines, head)

    if len(lines) < 4 or any(too_similar(l, head) for l in lines):
        raw_lines2 = _gen_bullets(context, fact_hints, strict=True)
        lines2 = filter_copies(dedupe_lines(raw_lines2), head)
        if len(lines2) >= 4:
            lines = lines2

    if len(lines) < 4:
        lines = extractive_fallback(context, k=5)

    text = "\n".join(f"- {l}" for l in lines[:5])
    if is_likely_english(text):
        text = translate_to_fr(text)
    return text

# =============
# Bluesky client
# =============
def bsky_client() -> Client:
    handle = os.environ.get("BSKY_HANDLE")
    pwd = os.environ.get("BSKY_PASSWORD")
    if not handle or not pwd:
        raise SystemExit("Missing BSKY_HANDLE or BSKY_PASSWORD")
    c = Client()
    c.login(handle, pwd)
    return c

def already_posted_recently(client: Client, link: str, self_handle: str, lookback: int = 25) -> bool:
    """Vérifie si ce lien a déjà été posté récemment (évite re-post jours suivants)."""
    try:
        feed = client.get_author_feed(self_handle, {"limit": lookback})
        for item in feed.get("feed", []):
            rec = item.get("post", {}).get("record", {})
            txt = (rec.get("text") or "").strip()
            if link and link in txt:
                return True
            embed = item.get("post", {}).get("embed", {})
            ext = embed.get("external", {}) if isinstance(embed, dict) else {}
            if isinstance(ext, dict) and link and (ext.get("uri") == link):
                return True
    except Exception:
        pass
    return False

def post_bsky(client: Client, text: str, link: str | None = None, include_link: bool = False):
    if os.environ.get("DRY_RUN") == "1":
        preview = text if len(text) <= 295 else (text[:292].rstrip() + "…")
        print("[DRY_RUN] POST:", preview, "| LINK:", link if include_link else "(none)")
        return {"uri": "dryrun://post", "cid": "dryrun"}  # faux post pour la suite
    t = (text or "").strip()
    if len(t) > 295:
        t = t[:292].rstrip() + "…"
    embed = None
    if include_link and link:
        try:
            embed = models.AppBskyEmbedExternal.Main(
                external=models.AppBskyEmbedExternal.External(
                    uri=link, title="Source", description=""
                )
            )
        except Exception as e:
            print("[WARN] embed externe KO:", e)
            embed = None
    return client.send_post(text=t, embed=embed)

def reply_with_link_card(client: Client, parent_post: dict, link: str):
    if not parent_post or not link:
        print("[INFO] Pas de parent ou pas de lien pour reply.")
        return
    try:
        embed = models.AppBskyEmbedExternal.Main(
            external=models.AppBskyEmbedExternal.External(uri=link, title="Source", description="")
        )
        reply_ref = {"root": {"uri": parent_post["uri"], "cid": parent_post["cid"]},
                     "parent": {"uri": parent_post["uri"], "cid": parent_post["cid"]}}
        client.send_post(text="Source :", embed=embed, reply_to=reply_ref)
        print("[OK] Reply Source posté.")
    except Exception as e:
        print("[ERROR] Reply Source KO:", e)

# ==========================
# Actions sociales (optionnel)
# ==========================
def search_and_like(client: Client, cfg: dict) -> int:
    rules = cfg.get("social_rules", {})
    if not rules or not rules.get("enable_likes", False):
        return 0
    max_likes = int(rules.get("max_likes_per_run", 0))
    if max_likes <= 0:
        return 0
    keywords = rules.get("keywords_for_social", [])
    whitelist = set(rules.get("accounts_whitelist", []))
    min_like = int(rules.get("min_engagement_like", 5))
    liked = 0
    for kw in keywords:
        if liked >= max_likes: break
        try:
            res = client.app.bsky.feed.search_posts({"q": kw, "limit": 10})
        except Exception:
            continue
        posts = res.get("posts", []) if isinstance(res, dict) else []
        for post in posts:
            if liked >= max_likes: break
            try:
                author = post["author"]["handle"]
                like_count = post.get("likeCount", 0) or 0
                uri, cid = post.get("uri"), post.get("cid")
                if not uri or not cid:
                    continue
                if (author in whitelist) or (like_count >= min_like):
                    try:
                        if os.environ.get("DRY_RUN") == "1":
                            print(f"[DRY_RUN] Aurait liké: {uri}")
                        else:
                            client.like(uri, cid)
                        liked += 1
                    except Exception:
                        pass
            except Exception:
                pass
    return liked

def maybe_follow_accounts(client: Client, cfg: dict) -> int:
    rules = cfg.get("social_rules", {})
    if not rules or not rules.get("enable_follows", False):
        return 0
    max_follows = int(rules.get("max_follows_per_run", 0))
    if max_follows <= 0:
        return 0
    whitelist = rules.get("accounts_whitelist", [])
    hours = int(rules.get("follow_only_if_posted_recently_hours", 72))
    cutoff = datetime.now(timezone.utc) - timedelta(hours=hours)
    followed = 0
    for handle in whitelist:
        if followed >= max_follows: break
        try:
            profile = client.get_profile(handle)
            if profile.get("viewer", {}).get("following"):
                continue
            feed = client.get_author_feed(handle, {"limit": 5})
            has_recent = False
            for item in feed.get("feed", []):
                ts = item.get("post", {}).get("record", {}).get("createdAt")
                if ts:
                    dt = datetime.fromisoformat(ts.replace("Z", "+00:00"))
                    if dt >= cutoff:
                        has_recent = True
                        break
            if has_recent:
                if os.environ.get("DRY_RUN") == "1":
                    print(f"[DRY_RUN] Aurait suivi: {handle}")
                else:
                    client.follow(profile["did"])
                followed += 1
        except Exception:
            pass
    return followed

# =====
# Main
# =====
def main():
    load_news_config()

    best = pick_best_item()
    if not best:
        print("Aucun item au-dessus du seuil (ou tous vus/répétés), fin du run.")
        return

    _, title, summary, link = best
    even_day = (date.today().toordinal() % 2 == 0)
    include_link_main = bool(POSTING.get("include_link_in_main", False))
    include_link_reply = bool(POSTING.get("include_link_in_reply", True))

    c = bsky_client()

    # 2e ceinture anti-redite via Bluesky
    if link and already_posted_recently(c, link, os.environ.get("BSKY_HANDLE", ""), lookback=25):
        print("Lien déjà posté récemment (Bluesky) — on saute ce run.")
        return

    # Construction du contenu
    if even_day and os.environ.get("HF_TOKEN"):
        context, fulltext = build_context(title, summary, link)
        signals = extract_signals(fulltext or context)
        hints = make_fact_hints(signals)

        if (len((fulltext or "")) < 800) and (not signals["actors"] and not signals["numbers"]):
            print("Article pauvre (peu de matière). Sortie sans poster.")
            return

        wakeup = summarize_5_lines(context, hints)
        res = post_bsky(c, wakeup, link=link, include_link=include_link_main)
    else:
        teaser = f"Lecture conseillée 👇 {title}"
        res = post_bsky(c, teaser, link=link, include_link=include_link_main)

    if os.environ.get("DRY_RUN") == "1":
        return

    posted = bool(res)
    if posted and link:
        remember_post(link, title)

    if include_link_reply and link and res:
        reply_with_link_card(c, res, link)

    # Actions sociales
    try:
        liked = search_and_like(c, CFG)
        followed = maybe_follow_accounts(c, CFG)
        print(f"Social actions: liked={liked}, followed={followed}")
    except Exception:
        pass

# --- Édition boursière. Installation pour le rendu : python -m pip install matplotlib
# Exemple : python bot.py marche --csv clotures.csv --source "Euronext"
# CSV UTF-8, dates ISO, cours en EUR, point décimal, lignes de clôture communes :
# date,spatial,robotique,crypto
# Séries Euronext : IE000YU9K6K2, LU1861132840, CH1135202179, lignes EUR.
# Ajouter --publier pour envoyer le PNG via BSKY_HANDLE et BSKY_PASSWORD.
# --url accepte un fichier CSV HTTPS de même format, si la récupération est permise.

THEMES = (
    ("Spatial", "spatial", "du spatial", "#146652"),
    ("Robotique & IA", "robotique", "de la robotique et de l’IA", "#385ba0"),
    ("Crypto", "crypto", "de la crypto", "#964d32"),
)


def market_closes(args):
    import csv
    from decimal import Decimal, InvalidOperation
    from io import StringIO
    from urllib.parse import urlparse
    from urllib.request import urlopen

    size_limit = 2_000_000
    if args.url:
        if urlparse(args.url).scheme != "https":
            raise ValueError("Le fichier distant doit être accessible en HTTPS.")
        with urlopen(args.url, timeout=25) as response:
            data = response.read(size_limit + 1)
    else:
        with args.csv.open("rb") as file:
            data = file.read(size_limit + 1)
    if len(data) > size_limit:
        raise ValueError("Le CSV dépasse 2 Mo.")
    reader = csv.DictReader(StringIO(data.decode("utf-8-sig")))
    keys = [theme[1] for theme in THEMES]
    if not reader.fieldnames or not {"date", *keys}.issubset(reader.fieldnames):
        raise ValueError("Colonnes requises : date,spatial,robotique,crypto")
    rows = {}
    for row in reader:
        try:
            day = date.fromisoformat(row["date"])
            prices = tuple(Decimal(row[key]) for key in keys)
            if day in rows or any(not value.is_finite() or value <= 0 for value in prices):
                raise ValueError()
        except (ValueError, TypeError, InvalidOperation) as error:
            raise ValueError(f"CSV ligne {reader.line_num} : date en double ou clôture invalide.") from error
        rows[day] = prices
    return rows


EURONEXT_SOURCE = "Euronext Paris · transactions différées"
EURONEXT_URL = (
    "https://marketdata.euronext.com/data-reporting-service/trades-file/download/"
    "ETFS_FUNDS/PREVIOUS_TRADING_DAY/PAR"
)
EURONEXT_PRODUCTS = ("IE000YU9K6K2", "LU1861132840", "CH1135202179")
EURONEXT_NOTICE = (
    "© {year} Euronext N.V. All Rights Reserved. The information, data, analysis and delayed "
    "(pre- and post-)trade data contained herein (i) include the proprietary information of "
    "Euronext and its content providers, (ii) may not be copied or further disseminated, "
    "by any media whatsoever, except as specifically authorized by Euronext, (iii) do not "
    "constitute investment advice, (iv) are provided solely for informational purposes and "
    "(v) are not warranted to be complete, accurate or timely."
)


def euronext_snapshot(archive):
    import csv
    import io
    import zipfile
    from decimal import Decimal, InvalidOperation

    last = {}
    with zipfile.ZipFile(archive) as zipped:
        member, = [entry for entry in zipped.infolist() if entry.filename.endswith(".csv")]
        if member.file_size > 80_000_000:
            raise ValueError("Le fichier Euronext décompressé dépasse 80 Mo.")
        with io.TextIOWrapper(zipped.open(member), encoding="utf-8-sig") as file:
            next(file, None)  # Mention d’Euronext précédant l’en-tête CSV.
            for row in csv.DictReader(file):
                isin = row["MifidInstrumentID"]
                if (isin not in EURONEXT_PRODUCTS or row["Venue"] != "XPAR"
                        or row["MifidCurrency"] != "EUR" or row["MmtMarketMechanism"] != "1"
                        or row["MmtModificationIndicator"] != "-"
                        or row["MmtContributionToPrice"] != "-"):
                    continue
                try:
                    stamp = datetime.fromisoformat(row["TradingDateTime"])
                    price = Decimal(row["MifidPrice"])
                    if stamp.tzinfo is None or not price.is_finite() or price <= 0:
                        continue
                except (ValueError, InvalidOperation):
                    continue
                if isin not in last or stamp > last[isin][0]:
                    last[isin] = stamp, price
    missing = [isin for isin in EURONEXT_PRODUCTS if isin not in last]
    if missing:
        raise ValueError("Transactions admissibles absentes : " + ", ".join(missing))
    days = {stamp.date() for stamp, _ in last.values()}
    if len(days) != 1:
        raise ValueError("Les transactions retenues ne datent pas de la même séance.")
    return days.pop(), tuple(last[isin][1] for isin in EURONEXT_PRODUCTS)


def restore_sessions(rows, archive=Path('archive-euronext')):
    from types import SimpleNamespace

    # Keep the primary observations when both sources contain a session.
    for path in sorted(archive.glob('*.csv')):
        try:
            saved = market_closes(SimpleNamespace(csv=path, url=None))
        except (ValueError, OSError) as exc:
            print(f'Archive ignorée ({path}) : {exc}')
            continue
        for day in saved.keys() - rows.keys():
            rows[day] = saved[day]
            print(f'Séance récupérée depuis {path} : {day}')


def weekly_window(rows, start, cutoff):
    baseline = start - timedelta(days=3)
    expected = [baseline] + [start + timedelta(days=i) for i in range(5)
                             if start + timedelta(days=i) <= cutoff]
    available = [day for day in expected if day in rows]
    if len(available) < 2:
        raise ValueError('Deux séances au minimum sont nécessaires pour comparer les cours.')
    missing = [day for day in expected if day not in rows]
    note = ''
    if missing:
        note = 'Données absentes : ' + ', '.join(day.strftime('%d/%m') for day in missing)
        print(note)
    return {day: rows[day] for day in available}, available[1], available[-1], note


def collect_euronext(arguments):
    import argparse
    import csv
    import io
    import tempfile
    import zipfile
    from urllib.request import urlopen

    parser = argparse.ArgumentParser(description="Archive les derniers échanges Euronext Paris.")
    parser.add_argument("--historique", type=Path, default=Path("equinoxes-euronext.csv"))
    args = parser.parse_args(arguments)
    try:
        with urlopen(EURONEXT_URL, timeout=30) as response:
            content = response.read(12_000_001)
        if len(content) > 12_000_000:
            raise ValueError("Le téléchargement Euronext dépasse 12 Mo.")
        day, prices = euronext_snapshot(io.BytesIO(content))
        age = (datetime.now(timezone.utc).date() - day).days
        if not 0 <= age <= 5:
            raise ValueError(f"Le fichier Euronext est périmé ou daté dans le futur ({day}).")
        from types import SimpleNamespace
        path = args.historique
        rows = market_closes(SimpleNamespace(csv=path, url=None)) if path.exists() else {}
        restore_sessions(rows)
        rows[day] = prices
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="",
                                         dir=path.parent, delete=False) as file:
            temporary = Path(file.name)
            try:
                writer = csv.writer(file)
                writer.writerow(["date", *(theme[1] for theme in THEMES)])
                writer.writerows((session.isoformat(), *rows[session]) for session in sorted(rows))
                file.close()
                temporary.replace(path)
            finally:
                temporary.unlink(missing_ok=True)
        print(f"Euronext : séance du {day} enregistrée, {len(rows)} séances conservées.")
    except (ValueError, OSError, KeyError, zipfile.BadZipFile) as error:
        parser.exit(1, f"Collecte Euronext indisponible : {error}\n")


def market_period(args):
    from zoneinfo import ZoneInfo

    today = datetime.now(ZoneInfo("Europe/Brussels")).date()
    cutoff = args.fin
    if cutoff is None and args.periode == "semaine":
        cutoff = today - timedelta(days=(today.weekday() - 5) % 7 + 1)
    elif cutoff is None:
        cutoff = today.replace(day=1) - timedelta(days=1)
    if cutoff >= today:
        raise ValueError("Choisis une date de fin déjà passée.")
    if args.periode == "semaine":
        start = cutoff - timedelta(days=cutoff.weekday())
    elif args.periode == "mois":
        start = cutoff.replace(day=1)
    else:
        start = cutoff.replace(month=1, day=1)
    return start, cutoff


def market_series(rows, start, cutoff):
    earlier = [day for day in rows if day < start]
    days = sorted(day for day in rows if start <= day <= cutoff)
    if not earlier or not days:
        raise ValueError("Il faut des clôtures dans la période et avant son début.")
    baseline = max(earlier)
    expected_end = cutoff - timedelta(days=max(0, cutoff.weekday() - 4))
    if (start - baseline).days > 5 or days[-1] != expected_end:
        raise ValueError("Clôture de référence manquante. En cas de jour férié en fin de période, indique la dernière séance avec --fin.")
    days.insert(0, baseline)
    series = [[(rows[day][index] / rows[baseline][index] - 1) * 100 for day in days]
              for index in range(len(THEMES))]
    return days, series


def format_change(value):
    rounded = round(value, 1)
    if rounded == 0:
        return "0,0 %"
    return f"{rounded:+.1f}".replace(".", ",").replace("-", "−") + " %"


def market_verdict(series, period):
    from decimal import Decimal

    endings = [values[-1] for values in series]
    top = max(endings)
    leaders = [i for i, value in enumerate(endings) if round(value, 1) == round(top, 1)]
    result = format_change(top)
    if len(leaders) > 1:
        names = " et ".join(THEMES[index][0] for index in leaders)
        return f"{names} à égalité à l’arrondi · {result}"
    name, _, wording, _ = THEMES[leaders[0]]
    if top < 0:
        return f"{name} résiste le mieux · {result}"
    if top == Decimal(0):
        return f"{name} termine stable et en tête · {result}"
    label = {"semaine": "Semaine", "mois": "Mois", "ytd": "En tête depuis janvier"}[period]
    return f"{label} {wording} · {result}" if period != "ytd" else f"{label} : {name} · {result}"


def draw_market_chart(path, days, series, verdict, source, period, note=""):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter, MaxNLocator

    background, ink, muted = "#f7f4ec", "#202a2c", "#586365"
    figure = plt.figure(figsize=(12, 6.5), facecolor=background)
    euronext = source == EURONEXT_SOURCE
    label = {"semaine": "LA SEMAINE", "mois": "LE MOIS", "ytd": "DEPUIS JANVIER"}[period]
    figure.text(.065, .91, label, fontsize=13, weight="bold", color="#146652")
    figure.text(.063, .807, "Equinoxes stratégies", fontsize=40, family="DejaVu Serif", color=ink)
    subtitle = ("Derniers prix échangés sur le carnet, en base 100" if euronext
                else "L’évolution des valeurs auxquelles nous croyons.")
    figure.text(.065, .746, subtitle, fontsize=15, color=muted)
    if note:
        figure.text(.31, .697, note, fontsize=11, color="#994500")
    figure.text(.065, .697, f"{days[0]:%d/%m/%Y} → {days[-1]:%d/%m/%Y}", fontsize=11, color=muted)
    low = min(float(min(values)) for values in series)
    high = max(float(max(values)) for values in series)
    padding = max((high - low) * .11, .3)
    tick_indices = sorted({round(i * (len(days) - 1) / min(5, len(days) - 1))
                           for i in range(min(6, len(days)))})
    for index, ((name, _, _, color), values) in enumerate(zip(THEMES, series)):
        x = .08 + .303 * index
        figure.text(x, .626, name, fontsize=17, weight="bold", color=ink)
        figure.text(x, .551, format_change(values[-1]), fontsize=26, weight="bold", color=color)
        ax = figure.add_axes([x, .28, .235, .249], facecolor=background)
        points = range(len(days))
        numeric = [float(value) for value in values]
        ax.plot(points, numeric, color=color, lw=2.7, zorder=3)
        ax.fill_between(points, 0, numeric, color=color, alpha=.09)
        ax.scatter(len(days) - 1, numeric[-1], color=color, s=36, zorder=4)
        ax.set(ylim=(low - padding, high + padding), xticks=tick_indices,
               xticklabels=[days[i].strftime("%d/%m") for i in tick_indices])
        ax.yaxis.set_major_locator(MaxNLocator(4))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g} %".replace(".", ",")))
        ax.grid(axis="y", color="#dfddd5", linewidth=.7)
        ax.axhline(0, color="#8e9693", lw=1)
        ax.tick_params(length=0, labelsize=9, colors=muted)
        for spine in ax.spines.values():
            spine.set_visible(False)
    figure.add_artist(plt.Line2D([.065, .935], [.204, .204], transform=figure.transFigure, color="#c8cec5"))
    figure.text(.065, .115, verdict, fontsize=20, family="DejaVu Serif", weight="bold", color="#146652")
    figure.text(.065, .079 if euronext else .049,
                f"EUR · {source} · Calculs Equinoxes stratégies", fontsize=10, color=muted)
    if euronext:
        import textwrap
        notice = EURONEXT_NOTICE.format(year=days[-1].year)
        figure.text(.065, .009, textwrap.fill(notice, width=132), fontsize=7.5, color=muted)
    figure.savefig(path, dpi=144)
    plt.close(figure)


def publish_market(args, image, caption, alt):
    from atproto import Client

    handle, password = os.getenv("BSKY_HANDLE"), os.getenv("BSKY_PASSWORD")
    if not handle or not password:
        raise ValueError("Renseigne BSKY_HANDLE et BSKY_PASSWORD pour publier.")
    client = Client()
    profile = client.login(handle, password)
    repo = profile.did
    collection = "app.bsky.feed.post"
    # Identifiant TID stable par date d’édition et période (anti-doublon).
    stamp = (args.cutoff - date(1970, 1, 1)).days * 86_400_000_000
    tid = (stamp << 10) | {"semaine": 913, "mois": 914, "ytd": 915}[args.periode]
    rkey = "".join("234567abcdefghijklmnopqrstuvwxyz"[(tid >> shift) & 31] for shift in range(60, -1, -5))
    blob = client.upload_blob(image.read_bytes()).blob
    client.com.atproto.repo.create_record({
        "repo": repo, "collection": collection, "rkey": rkey,
        "record": {
            "$type": collection, "text": caption, "langs": ["fr"],
            "createdAt": datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z"),
            "embed": {"$type": "app.bsky.embed.images",
                      "images": [{"image": blob.model_dump(by_alias=True, exclude_none=True), "alt": alt,
                                  "aspectRatio": {"width": 1728, "height": 936}}]},
        },
    })


def market_main(arguments):
    import argparse

    parser = argparse.ArgumentParser(description="Génère l’édition boursière Equinoxes stratégies.")
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--csv", type=Path)
    inputs.add_argument("--url", help="URL HTTPS d’un CSV autorisé")
    parser.add_argument("--source", required=True, help="Source réelle des clôtures en EUR")
    parser.add_argument("--periode", choices=("semaine", "mois", "ytd"), default="semaine")
    parser.add_argument("--fin", type=date.fromisoformat, help="Date de fin ISO (AAAA-MM-JJ)")
    parser.add_argument("--sortie", type=Path, default=Path("equinoxes.png"))
    parser.add_argument("--publier", action="store_true")
    args = parser.parse_args(arguments)
    try:
        source = args.source.strip()
        if not source or len(source) > 65 or not source.isprintable():
            raise ValueError("Indique une source réelle sur une ligne (65 caractères maximum).")
        if args.sortie.suffix.lower() != ".png":
            raise ValueError("La sortie doit être un fichier PNG.")
        start, args.cutoff = market_period(args)
        rows = market_closes(args)
        note = ''
        end = args.cutoff
        if source == EURONEXT_SOURCE and args.periode == 'semaine':
            if args.csv and args.csv.name == 'equinoxes-euronext.csv':
                restore_sessions(rows)
            rows, start, end, note = weekly_window(rows, start, end)
        days, series = market_series(rows, start, end)
        verdict = market_verdict(series, args.periode)
        if note:
            verdict = f'Variation du {days[0]:%d/%m} au {days[-1]:%d/%m} · données partielles'
        draw_market_chart(args.sortie, days, series, verdict, source, args.periode, note)
        values = " · ".join(f"{theme[0]} {format_change(points[-1])}"
                            for theme, points in zip(THEMES, series))
        caption = f"Equinoxes stratégies · {days[-1]:%d/%m/%Y}\n{verdict}\n{values}\nSource : {source}."
        if note:
            caption += "\n" + note
        edition = caption
        if source == EURONEXT_SOURCE:
            edition += "\n\n" + EURONEXT_NOTICE.format(year=days[-1].year)
        args.sortie.with_suffix(".txt").write_text(edition + "\n", encoding="utf-8")
        print(caption)
        if args.publier and os.getenv("DRY_RUN") != "1":
            alt = f"Courbes en base 100 du {days[0]:%d/%m/%Y} au {days[-1]:%d/%m/%Y}. {values}."
            publish_market(args, args.sortie, caption, alt + (" " + note if note else ""))
    except (ValueError, OSError) as error:
        parser.exit(1, f"Édition indisponible : {error}\n")


if __name__ == "__main__":
    import sys

    if sys.argv[1:2] == ["marche"]:
        market_main(sys.argv[2:])
    elif sys.argv[1:2] == ["collecter-euronext"]:
        collect_euronext(sys.argv[2:])
    else:
        main()
