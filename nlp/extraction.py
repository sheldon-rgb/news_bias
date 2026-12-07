"""Get article text from a URL or pasted text."""
from __future__ import annotations

import json
from urllib.parse import urlparse

import requests
from bs4 import BeautifulSoup

from .preprocess import clean_text, split_sentences
from .types import Article

HEADERS = {
    "User-Agent": ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) "
                   "Chrome/124.0 Safari/537.36"),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
}


class FetchError(ValueError):
    """A link could not be read. The message is written for the end user."""
MIN_WORDS = 25


def source_from_url(url: str) -> str:
    return urlparse(url).netloc.lower().removeprefix("www.") or "unknown"


def _ld_json_article(soup) -> tuple[str, str]:
    """Many news sites embed the clean article text as schema.org JSON-LD (articleBody)."""
    def walk(o):
        if isinstance(o, dict):
            if o.get("articleBody"):
                yield o
            for v in o.values():
                yield from walk(v)
        elif isinstance(o, list):
            for v in o:
                yield from walk(v)

    for tag in soup.find_all("script", attrs={"type": "application/ld+json"}):
        try:
            data = json.loads(tag.string or "")
        except (json.JSONDecodeError, TypeError):
            continue
        for node in walk(data):
            body = BeautifulSoup(str(node["articleBody"]), "html.parser").get_text(" ", strip=True)
            if len(body.split()) >= 60:
                return str(node.get("headline", "")).strip(), body
    return "", ""


def parse_html(html: str) -> tuple[str, str]:
    """Return (title, body_text) from raw HTML using BeautifulSoup heuristics."""
    soup = BeautifulSoup(html, "html.parser")
    ld_title, ld_body = _ld_json_article(soup)
    for tag in soup(["script", "style", "noscript", "header", "footer", "nav", "aside", "form", "figure"]):
        tag.decompose()

    title = ""
    og = soup.find("meta", attrs={"property": "og:title"})
    if og and og.get("content"):
        title = og["content"].strip()
    elif soup.find("h1"):
        title = soup.find("h1").get_text(" ", strip=True)
    elif soup.title:
        title = soup.title.get_text(strip=True)

    title = ld_title or title
    if ld_body:
        return title, ld_body

    container = soup.find("article") or soup.find(attrs={"itemprop": "articleBody"}) or soup.body or soup
    paras = [p.get_text(" ", strip=True) for p in container.find_all("p")]
    paras = [p for p in paras if len(p.split()) >= 8]
    if len(paras) < 3:  # <article> was too thin; widen the net
        paras = [p.get_text(" ", strip=True) for p in soup.find_all("p")]
        paras = [p for p in paras if len(p.split()) >= 8]
    return title, "\n".join(paras)


def make_article(idx: int, source: str, title: str, text: str, url: str = "") -> Article:
    text = clean_text(text)
    if len(text.split()) < MIN_WORDS:
        raise ValueError(f"Article {idx} has too little text ({len(text.split())} words). Paste the full article.")
    art = Article(id=f"A{idx}", source=(source or source_from_url(url) or f"Source {idx}").strip(),
                  title=clean_text(title) or "(no headline)", text=text, url=url)
    art.sentences = split_sentences(text)
    return art


def fetch_article(idx: int, url: str, source: str = "", timeout: int = 15) -> Article:
    host = source_from_url(url)
    paste_tip = "Open the article in your browser, press Ctrl+A then Ctrl+C, and paste the text here instead."
    try:
        resp = requests.get(url, headers=HEADERS, timeout=timeout)
    except requests.RequestException:
        raise FetchError(f"Could not reach {host}. Check the link and your internet. {paste_tip}") from None
    if resp.status_code in (401, 402, 403, 429, 451):
        raise FetchError(f"{host} blocks automatic reading (error {resp.status_code}). {paste_tip}")
    if resp.status_code >= 400:
        raise FetchError(f"{host} returned error {resp.status_code}. Check the link. {paste_tip}")
    title, body = parse_html(resp.text)
    if len(body.split()) < MIN_WORDS:
        raise FetchError(f"Could not find the article text on {host} (the page may load it with JavaScript). {paste_tip}")
    return make_article(idx, source or host, title, body, url)
