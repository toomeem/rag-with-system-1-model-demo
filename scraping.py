import concurrent.futures
import json
import time
import urllib.request
from collections import deque
from urllib.parse import quote, urldefrag, urljoin, urlparse

from bs4 import BeautifulSoup

headers = {
  "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/58.0.3029.110 Safari/537.36 Edge/16.16299",
}

base_urls = [
  "https://gta.wiki/",
]

REQUEST_TIMEOUT_SECONDS = 30
MAX_THREAD_COUNT = 10
SKIPPED_EXTENSIONS = (
  ".pdf", ".ashx", ".jpg", ".jpeg", ".png", ".gif", ".svg", ".webp", ".ico",
  ".css", ".js", ".zip", ".mp3", ".mp4", ".webm",
)
SKIPPED_PATH_PREFIXES = ("/login",)


def normalize_url(url, parent_url=None):
  if parent_url:
    url = urljoin(parent_url, url)
  url, _ = urldefrag(url)
  url = quote(url, safe=":/?&=%+@!$'()*,;~")
  if urlparse(url).path == "":
    url += "/"
  return url


def is_same_site(url, base_url):
  parsed = urlparse(url)
  return parsed.scheme in ("http", "https") and parsed.netloc.lower() == urlparse(base_url).netloc.lower()


def should_skip(url):
  parsed = urlparse(url)
  path = parsed.path.lower()
  return (
    parsed.query != ""
    or path.endswith(SKIPPED_EXTENSIONS)
    or path.startswith(SKIPPED_PATH_PREFIXES)
    or "pagenotfound" in url.lower()
  )


def fetch_page(url):
  req = urllib.request.Request(url=url, headers=headers)
  try:
    with urllib.request.urlopen(req, timeout=REQUEST_TIMEOUT_SECONDS) as page:
      if "text/html" not in page.headers.get("Content-Type", ""):
        return None
      print(page.geturl())
      return page.read().decode("utf-8", errors="ignore"), page.geturl()
  except Exception as e:
    print(f"Error: {url} -> {e}")
    return None


def is_not_found_page(soup):
  return soup.title is not None and "not found" in soup.title.get_text().lower()


def extract_links(soup, page_url, base_url):
  for anchor in soup.find_all("a", href=True):
    link = normalize_url(anchor["href"], page_url)
    if is_same_site(link, base_url) and not should_skip(link):
      yield link


def collect_urls(base_url, max_pages=None):
  print(f"Collecting URLs for {base_url}...")
  start_url = normalize_url(base_url)
  queue = deque([start_url])
  seen = {start_url}
  visited = set()
  visited_urls = []
  while queue and (max_pages is None or len(visited_urls) < max_pages):
    url = queue.popleft()
    if url in visited:
      continue
    result = fetch_page(url)
    if result is None:
      continue
    html, final_url = result
    final_url = normalize_url(final_url)
    if final_url != url:
      if not is_same_site(final_url, base_url) or should_skip(final_url) or final_url in visited:
        continue
      seen.add(final_url)
    soup = BeautifulSoup(html, "html.parser")
    if is_not_found_page(soup):
      continue
    visited.add(final_url)
    visited_urls.append(final_url)
    print(f"[{len(visited_urls)}] {final_url}")
    for link in extract_links(soup, final_url, base_url):
      if link not in seen:
        seen.add(link)
        queue.append(link)
  return visited_urls


def main(base_urls):
  start = time.time()
  thread_count = min(MAX_THREAD_COUNT, len(base_urls))
  with concurrent.futures.ThreadPoolExecutor(max_workers=thread_count) as executor:
    all_urls_dict = dict(zip(base_urls, executor.map(collect_urls, base_urls)))

  with open("urls.json", "w") as f:
    json.dump(all_urls_dict, f, indent=2)

  print(f"\nTotal URLs: {sum(len(urls) for urls in all_urls_dict.values())}")
  print(f"\nTime taken: {time.time() - start:.2f} seconds")


if __name__ == "__main__":
  main(base_urls)
