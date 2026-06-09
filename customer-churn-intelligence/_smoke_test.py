"""Smoke test: hit each Streamlit page endpoint and verify status codes."""
import urllib.request
import urllib.error
import time

BASE = "http://127.0.0.1:8501"
PAGES = [
    ("Home (app.py)", "/"),
    ("Static", "/static/index.html"),
    ("Health", "/healthz"),
    ("Script health", "/_stcore/health"),
]

print("Waiting 5s for server to be ready...")
time.sleep(5)

for label, path in PAGES:
    url = BASE + path
    try:
        req = urllib.request.Request(url, method="GET")
        with urllib.request.urlopen(req, timeout=15) as resp:
            code = resp.getcode()
            body = resp.read(200).decode("utf-8", errors="replace")
            print(f"OK  {code}  {label:20s}  {url}")
            print(f"     body[:200] = {body[:200]!r}")
    except urllib.error.HTTPError as e:
        print(f"HTTP {e.code}  {label:20s}  {url}  -- {e.reason}")
    except Exception as e:
        print(f"ERR       {label:20s}  {url}  -- {e}")

print("\nDone.")
