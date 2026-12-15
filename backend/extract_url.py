"""Download a news page from a link and extract its article text (POST /extract/url).

Safety: the server downloads whatever address the user sends, so every address (and every redirect)
is checked first; only public internet addresses are allowed, never this computer or a private network
(this blocks "server-side request forgery", where a user makes the server fetch internal pages).
"""

import ipaddress
import json
import socket
import time
from urllib.parse import urljoin, urlsplit

import requests
import trafilatura

from errors import ApiError
from validation import truncate_text

TIMEOUT_SECONDS = 10           # total time allowed for downloading one page
MAX_PAGE_BYTES = 10_000_000    # 10 MB: some news pages embed large scripts in the HTML; stops huge downloads
MAX_REDIRECTS = 3
MIN_ARTICLE_WORDS = 5          # same minimum as POST /predict
HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; MisinfoDetector/1.0; university project)"}


def _check_address(url: str) -> None:
    """Allow only http(s) links whose host resolves to public internet addresses."""
    parts = urlsplit(url)
    if parts.scheme not in ("http", "https"):
        raise ApiError(422, "INVALID_URL", "Only http:// and https:// links are supported.")
    if not parts.hostname:
        raise ApiError(422, "INVALID_URL", "This is not a valid web address.")
    try:
        port = parts.port or (443 if parts.scheme == "https" else 80)
    except ValueError:                                     # e.g. ":99999" or ":abc"
        raise ApiError(422, "INVALID_URL", "This is not a valid web address.")
    try:
        addresses = socket.getaddrinfo(parts.hostname, port, proto=socket.IPPROTO_TCP)
    except socket.gaierror:
        raise ApiError(422, "INVALID_URL", "This website address could not be found.")
    for *_, sockaddr in addresses:
        ip = ipaddress.ip_address(sockaddr[0])
        if not ip.is_global:   # loopback, private, link-local, reserved... anything not on the public internet
            raise ApiError(422, "INVALID_URL", "Links to local or private network addresses are not allowed.")


def _download(url: str) -> tuple[bytes, str]:
    """Return (page bytes, final address after redirects), with the checks, timeout and size limit."""
    started = time.monotonic()
    for _ in range(MAX_REDIRECTS + 1):
        _check_address(url)                               # checked again after every redirect
        try:
            resp = requests.get(url, headers=HEADERS, timeout=TIMEOUT_SECONDS,
                                allow_redirects=False, stream=True)
        except requests.Timeout:
            raise ApiError(504, "FETCH_TIMEOUT", f"The website did not answer within {TIMEOUT_SECONDS} seconds.")
        except requests.RequestException:
            raise ApiError(502, "FETCH_FAILED", "The website could not be reached.")
        if resp.is_redirect:                              # follow redirects one at a time, so each is checked
            url = urljoin(url, resp.headers.get("Location", ""))
            resp.close()
            continue
        break
    else:
        raise ApiError(502, "FETCH_FAILED", "The link redirects too many times.")

    with resp:
        if resp.status_code >= 400:
            reasons = {
                401: "This website needs a login or blocks automated access. Copy the article text instead.",
                403: "This website blocks automated access. Copy the article text instead.",
                404: "The page was not found. Check the link.",
                429: "This website is limiting requests. Try again later.",
            }
            detail = reasons.get(resp.status_code,
                                 f"The website returned an error (HTTP {resp.status_code}). Try again later.")
            raise ApiError(502, "FETCH_FAILED", detail)
        if "html" not in resp.headers.get("Content-Type", "").lower():
            raise ApiError(415, "UNSUPPORTED_FILE", "The link does not point to a web page.")
        body = b""
        for chunk in resp.iter_content(chunk_size=65536):  # read in pieces so limits apply while downloading
            body += chunk
            if len(body) > MAX_PAGE_BYTES:
                raise ApiError(413, "FILE_TOO_LARGE", "The page is too large (over 10 MB).")
            if time.monotonic() - started > TIMEOUT_SECONDS:
                raise ApiError(504, "FETCH_TIMEOUT", f"The website did not answer within {TIMEOUT_SECONDS} seconds.")
    return body, url


def extract_article(url: str) -> dict:
    """Download the page and return its article text and details, ready for POST /predict."""
    url = url.strip()
    body, final_url = _download(url)
    extracted = trafilatura.extract(body, url=final_url, output_format="json", with_metadata=True,
                                    include_comments=False, include_tables=False, favor_precision=True)
    data = json.loads(extracted) if extracted else {}
    text = (data.get("text") or "").strip()
    if len(text.split()) < MIN_ARTICLE_WORDS:
        raise ApiError(422, "NO_TEXT_FOUND", "No article text was found on this page.")
    text, truncated = truncate_text(text)
    return {
        "url": url,
        "final_url": final_url,                  # where the page really was, after redirects
        "title": data.get("title"),
        "site": data.get("sitename") or data.get("hostname"),
        "date": data.get("date"),
        "text": text,
        "truncated": truncated,                  # True when the article was cut to fit the 5,000-character limit
    }
