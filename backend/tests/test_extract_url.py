"""Unit tests for extract_url.py: address checks, downloading and article extraction.

No real internet is used: the DNS lookup (socket.getaddrinfo) and the download (requests.get) are replaced
with fakes, so the tests are fast, work offline and always give the same result.
Run from backend/:  pytest tests/test_extract_url.py -v
"""

import ipaddress
import socket

import pytest
import requests

import extract_url
from errors import ApiError

# ---------- fake DNS ----------

FAKE_DNS = {
    "news.example.com": ["93.184.216.34"],                    # a public address
    "internal.example.com": ["10.0.0.5"],                     # a private company network
    "mixed.example.com": ["93.184.216.34", "192.168.0.10"],   # one public and one private address
    "localhost": ["127.0.0.1"],
}


def fake_getaddrinfo(host, port, *args, **kwargs):
    """Answer like socket.getaddrinfo, from FAKE_DNS; IP addresses written in the link resolve to themselves."""
    if host in FAKE_DNS:
        ips = FAKE_DNS[host]
    else:
        try:
            ips = [str(ipaddress.ip_address(host))]
        except ValueError:
            raise socket.gaierror("unknown host")
    return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (ip, port)) for ip in ips]


@pytest.fixture(autouse=True)
def no_real_dns(monkeypatch):
    monkeypatch.setattr(extract_url.socket, "getaddrinfo", fake_getaddrinfo)


# ---------- fake download ----------

class FakeResponse:
    """Just enough of a requests.Response for _download."""

    def __init__(self, status=200, content_type="text/html; charset=utf-8", body=b"<html></html>",
                 location=None, chunks=None):
        self.status_code = status
        self.headers = {"Content-Type": content_type}
        if location:
            self.headers["Location"] = location
        self.is_redirect = location is not None
        self._chunks = chunks if chunks is not None else [body]

    def iter_content(self, chunk_size=1):
        yield from self._chunks

    def close(self):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def fake_web(monkeypatch, pages):
    """Make requests.get answer from `pages` ({url: FakeResponse or exception}); returns the list of urls asked for."""
    asked = []

    def fake_get(url, **kwargs):
        asked.append(url)
        answer = pages[url]
        if isinstance(answer, Exception):
            raise answer
        return answer

    monkeypatch.setattr(extract_url.requests, "get", fake_get)
    return asked


def error_code(func, *args):
    """Run func and return the ApiError's (status, code); fails the test if no ApiError is raised."""
    with pytest.raises(ApiError) as info:
        func(*args)
    return info.value.status, info.value.code


# ---------- _check_address: allowed ----------

@pytest.mark.parametrize("url", [
    "https://news.example.com/article",
    "http://news.example.com/article?id=5#top",
    "https://news.example.com:8443/article",
])
def test_public_links_are_allowed(url):
    extract_url._check_address(url)                # no error means allowed


# ---------- _check_address: wrong kind of link ----------

@pytest.mark.parametrize("url", [
    "ftp://news.example.com/file.txt",
    "file:///C:/Windows/win.ini",
    "javascript:alert(1)",
    "news.example.com/article",                    # no http:// at all
    "",
])
def test_non_http_links_are_rejected(url):
    assert error_code(extract_url._check_address, url) == (422, "INVALID_URL")


def test_link_without_host_is_rejected():
    assert error_code(extract_url._check_address, "http://") == (422, "INVALID_URL")


@pytest.mark.parametrize("url", ["http://news.example.com:99999/", "http://news.example.com:abc/"])
def test_invalid_port_is_rejected(url):
    assert error_code(extract_url._check_address, url) == (422, "INVALID_URL")


def test_unknown_website_is_rejected():
    assert error_code(extract_url._check_address, "https://no-such-site.example.org/") == (422, "INVALID_URL")


# ---------- _check_address: security (no local or private addresses) ----------

@pytest.mark.parametrize("url", [
    "http://localhost:8000/history",               # this server itself
    "http://127.0.0.1/",                           # loopback
    "http://[::1]/",                               # loopback, IPv6
    "http://0.0.0.0/",
    "http://10.0.0.1/",                            # private networks
    "http://172.16.0.1/",
    "http://192.168.1.1/admin",                    # a home router
    "http://169.254.169.254/latest/meta-data/",    # cloud servers' secret settings page
    "http://internal.example.com/",                # a name that points to a private address
    "http://mixed.example.com/",                   # one private address is enough to refuse
])
def test_local_and_private_addresses_are_rejected(url):
    assert error_code(extract_url._check_address, url) == (422, "INVALID_URL")


# ---------- _download ----------

def test_download_returns_page_and_address(monkeypatch):
    fake_web(monkeypatch, {"https://news.example.com/a": FakeResponse(body=b"<html>hi</html>")})
    assert extract_url._download("https://news.example.com/a") == (b"<html>hi</html>", "https://news.example.com/a")


def test_redirect_is_followed(monkeypatch):
    fake_web(monkeypatch, {
        "https://news.example.com/old": FakeResponse(status=301, location="/new"),
        "https://news.example.com/new": FakeResponse(body=b"<html>moved</html>"),
    })
    body, final_url = extract_url._download("https://news.example.com/old")
    assert final_url == "https://news.example.com/new"


def test_redirect_to_private_address_is_rejected(monkeypatch):
    # A public page must not be able to send the server on to a private one
    asked = fake_web(monkeypatch, {
        "https://news.example.com/a": FakeResponse(status=302, location="http://192.168.1.1/admin"),
    })
    assert error_code(extract_url._download, "https://news.example.com/a") == (422, "INVALID_URL")
    assert asked == ["https://news.example.com/a"]  # the private address was never requested


def test_too_many_redirects(monkeypatch):
    fake_web(monkeypatch, {"https://news.example.com/loop": FakeResponse(status=302, location="/loop")})
    assert error_code(extract_url._download, "https://news.example.com/loop") == (502, "FETCH_FAILED")


@pytest.mark.parametrize("status, words", [
    (401, "login"), (403, "blocks automated access"), (404, "not found"), (429, "limiting"), (500, "HTTP 500"),
])
def test_website_errors_give_friendly_messages(monkeypatch, status, words):
    fake_web(monkeypatch, {"https://news.example.com/a": FakeResponse(status=status)})
    with pytest.raises(ApiError) as info:
        extract_url._download("https://news.example.com/a")
    assert (info.value.status, info.value.code) == (502, "FETCH_FAILED")
    assert words in info.value.detail


@pytest.mark.parametrize("content_type", ["application/pdf", "image/png", "application/json", ""])
def test_non_html_is_rejected(monkeypatch, content_type):
    fake_web(monkeypatch, {"https://news.example.com/a": FakeResponse(content_type=content_type)})
    assert error_code(extract_url._download, "https://news.example.com/a") == (415, "UNSUPPORTED_FILE")


def test_page_over_size_limit_is_rejected(monkeypatch):
    one_mb = b"x" * 1_000_000
    chunks = [one_mb] * 11                           # 11 MB, over the 10 MB limit
    fake_web(monkeypatch, {"https://news.example.com/a": FakeResponse(chunks=chunks)})
    assert error_code(extract_url._download, "https://news.example.com/a") == (413, "FILE_TOO_LARGE")


def test_page_at_size_limit_is_accepted(monkeypatch):
    chunks = [b"x" * extract_url.MAX_PAGE_BYTES]     # exactly 10 MB
    fake_web(monkeypatch, {"https://news.example.com/a": FakeResponse(chunks=chunks)})
    body, _ = extract_url._download("https://news.example.com/a")
    assert len(body) == extract_url.MAX_PAGE_BYTES


def test_timeout(monkeypatch):
    fake_web(monkeypatch, {"https://news.example.com/a": requests.Timeout()})
    assert error_code(extract_url._download, "https://news.example.com/a") == (504, "FETCH_TIMEOUT")


def test_connection_error(monkeypatch):
    fake_web(monkeypatch, {"https://news.example.com/a": requests.ConnectionError()})
    assert error_code(extract_url._download, "https://news.example.com/a") == (502, "FETCH_FAILED")


# ---------- extract_article (real trafilatura on a fake page) ----------

ARTICLE_HTML = """<html><head><title>Minister resigns after scandal</title></head><body>
<nav>Home | World | Sport</nav>
<article><h1>Minister resigns after scandal</h1>
<p>The health minister resigned on Tuesday after reports showed that public money had been spent on
private travel. The prime minister accepted the resignation and promised a full investigation.</p>
<p>Opposition leaders said the government had known about the problem for months and called for an
independent inquiry into how the spending was approved.</p></article>
<footer>Copyright News Example</footer></body></html>"""


def test_article_text_and_title_are_extracted(monkeypatch):
    fake_web(monkeypatch, {"https://news.example.com/a": FakeResponse(body=ARTICLE_HTML.encode())})
    result = extract_url.extract_article("  https://news.example.com/a  ")   # spaces around the link are removed
    assert result["url"] == "https://news.example.com/a"
    assert result["title"] == "Minister resigns after scandal"
    assert "health minister resigned on Tuesday" in result["text"]
    assert "Home | World | Sport" not in result["text"]      # menus are left out
    assert result["truncated"] is False


def test_page_without_article_text(monkeypatch):
    html = b"<html><body><nav>Home | Login</nav></body></html>"
    fake_web(monkeypatch, {"https://news.example.com/a": FakeResponse(body=html)})
    assert error_code(extract_url.extract_article, "https://news.example.com/a") == (422, "NO_TEXT_FOUND")


def test_long_article_is_truncated(monkeypatch):
    # Each paragraph is different: trafilatura drops repeated paragraphs
    paragraphs = "".join(f"<p>In meeting number {i}, the council discussed the budget for schools and hospitals "
                         f"and voted on proposal {i * 7} after a long debate.</p>" for i in range(80))
    html = f"<html><body><article><h1>Budget</h1>{paragraphs}</article></body></html>"
    fake_web(monkeypatch, {"https://news.example.com/a": FakeResponse(body=html.encode())})
    result = extract_url.extract_article("https://news.example.com/a")
    assert result["truncated"] is True
    assert len(result["text"]) <= 5000
