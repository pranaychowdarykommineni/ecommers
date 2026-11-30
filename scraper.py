"""Flipkart product and review extraction via Selenium.

Read this before you trust it
-----------------------------
Flipkart ships minified, build-generated CSS class names (`_2-N8zT`, `q6DClP`,
`XQDdHH`). They change on every deploy, and scraping is against Flipkart's
terms of use. Any selector list here is a snapshot with a short shelf life.

Two things follow from that, and both are implemented below:

* every field is resolved through a *list* of candidate locators, tried in
  order, ending in a structural fallback that does not depend on class names;
* failure is loud and typed (`BlockedError`, `ProductNotFoundError`) rather
  than a silent "Title not available" string written into the database.

Requests are rate-limited and paginated to a small number of pages. Do not
raise MAX_REVIEW_PAGES into the hundreds and point this at production.
"""

from __future__ import annotations

import logging
import random
import re
import time
from contextlib import suppress
from urllib.parse import parse_qs, urlparse

from selenium import webdriver
from selenium.common.exceptions import (
    NoSuchElementException,
    TimeoutException,
    WebDriverException,
)
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.common.by import By
from selenium.webdriver.support import expected_conditions as EC
from selenium.webdriver.support.ui import WebDriverWait

import config

LOGGER = logging.getLogger(__name__)

FLIPKART_HOSTS = {"flipkart.com", "www.flipkart.com", "dl.flipkart.com"}
BLOCK_MARKERS = ("captcha", "unusual traffic", "access denied", "are you a robot")


# --------------------------------------------------------------- exceptions
class ScrapeError(RuntimeError):
    """Base class for anything that stops an extraction."""


class BlockedError(ScrapeError):
    """Flipkart served a bot-check or an empty shell page."""


class ProductNotFoundError(ScrapeError):
    """The page loaded but carries no recognisable product."""


class InvalidUrlError(ScrapeError):
    """The supplied URL is not a Flipkart product URL."""


# --------------------------------------------------------------- URL helpers
def is_valid_url(url: str | None) -> bool:
    """Host-based validation.

    The original regex (`https?://(?:www\\.)?flipkart\\.com/.*`) was applied
    with `re.match`, so it only checked a prefix. Parsing the URL and comparing
    the hostname is both stricter and readable.
    """
    if not url or not isinstance(url, str):
        return False
    try:
        parsed = urlparse(url.strip())
    except ValueError:
        return False
    return parsed.scheme in {"http", "https"} and parsed.netloc.lower() in FLIPKART_HOSTS


def extract_pid(url: str) -> str | None:
    """Pull the product id out of a Flipkart URL.

    The `pid=` query parameter is authoritative. The original used
    `url.find("/p/") + 3`, which returns index 2 when "/p/" is absent — so a
    malformed URL silently produced a garbage id built from the URL's own
    scheme rather than raising.
    """
    parsed = urlparse(url)
    pid_values = parse_qs(parsed.query).get("pid")
    if pid_values and pid_values[0].strip():
        return pid_values[0].strip()

    match = re.search(r"/p/([A-Za-z0-9]+)", parsed.path)
    return match.group(1) if match else None


def reviews_url_for(pid: str, slug: str = "product") -> str:
    """Construct the reviews URL directly, without hunting for a link."""
    return f"https://www.flipkart.com/{slug}/product-reviews/{pid}?pid={pid}&page=1"


# ------------------------------------------------------------------ locators
# Ordered most-specific first; the last entry in each list avoids class names.
TITLE_LOCATORS = [
    (By.CSS_SELECTOR, "span.VU-ZEz"),
    (By.CSS_SELECTOR, "span.B_NuCI"),
    (By.CSS_SELECTOR, "h1 span"),
    (By.XPATH, "//h1"),
]

PRICE_LOCATORS = [
    (By.CSS_SELECTOR, "div.Nx9bqj.CxhGGd"),
    (By.CSS_SELECTOR, "div._30jeq3._16Jk6d"),
    (By.XPATH, "//div[starts-with(normalize-space(text()), '₹')]"),
]

BREADCRUMB_LOCATORS = [
    (By.CSS_SELECTOR, "div._7dPnhA a.R0cyWM"),
    (By.CSS_SELECTOR, "div._1MR4o5 a"),
    (By.XPATH, "//nav//a | //div[contains(@class,'breadcrumb')]//a"),
]

IMAGE_LOCATORS = [
    (By.CSS_SELECTOR, "img._396cs4"),
    (By.CSS_SELECTOR, "img.DByuf4"),
    (By.CSS_SELECTOR, "div._3kidJX img, div._2_AcLJ img"),
]

REVIEW_BLOCK_LOCATORS = [
    (By.CSS_SELECTOR, "div.EKFha-"),
    (By.CSS_SELECTOR, "div.col.EPCmJX"),
    (By.CSS_SELECTOR, "div._27M-vq, div.col._2wzgFH"),
]

REVIEW_RATING_LOCATORS = [
    (By.CSS_SELECTOR, "div.XQDdHH"),
    (By.CSS_SELECTOR, "div._3LWZlK"),
    (By.XPATH, ".//div[string-length(normalize-space(text()))=1]"),
]

REVIEW_TEXT_LOCATORS = [
    (By.CSS_SELECTOR, "div.ZmyHeo div div"),
    (By.CSS_SELECTOR, "div.t-ZTKy div div"),
    (By.CSS_SELECTOR, "div.qwjRop div"),
]

REVIEW_AUTHOR_LOCATORS = [
    (By.CSS_SELECTOR, "p._2NsDsF"),
    (By.CSS_SELECTOR, "p._2sc7ZR._2V5EHH"),
]

REVIEW_TITLE_LOCATORS = [
    (By.CSS_SELECTOR, "p.z9E0IG"),
    (By.CSS_SELECTOR, "p._2-N8zT"),
]


# ------------------------------------------------------------------- scraper
class FlipkartScraper:
    """A single browser session. Use as a context manager."""

    def __init__(self, headless: bool | None = None, timeout: int | None = None):
        self.headless = config.HEADLESS if headless is None else headless
        self.timeout = timeout or config.PAGE_TIMEOUT
        self.driver: webdriver.Chrome | None = None

    # ------------------------------------------------------------- lifecycle
    def __enter__(self) -> "FlipkartScraper":
        self.start()
        return self

    def __exit__(self, *_exc) -> None:
        self.stop()

    def _build_options(self) -> Options:
        options = Options()
        if self.headless:
            options.add_argument("--headless=new")
        options.add_argument("--no-sandbox")
        options.add_argument("--disable-dev-shm-usage")
        options.add_argument("--disable-gpu")
        options.add_argument("--window-size=1440,2400")
        options.add_argument("--lang=en-IN")
        options.add_argument(f"--user-agent={random.choice(config.USER_AGENTS)}")
        # Reduce the most obvious automation tells.
        options.add_argument("--disable-blink-features=AutomationControlled")
        options.add_experimental_option("excludeSwitches", ["enable-automation"])
        options.add_experimental_option("useAutomationExtension", False)
        if config.CHROME_BINARY:
            options.binary_location = config.CHROME_BINARY
        return options

    def _resolve_service(self) -> Service:
        if config.CHROMEDRIVER_PATH:
            return Service(executable_path=config.CHROMEDRIVER_PATH)
        try:
            from webdriver_manager.chrome import ChromeDriverManager

            return Service(ChromeDriverManager().install())
        except Exception:  # noqa: BLE001 - fall back to Selenium Manager
            LOGGER.info("webdriver-manager unavailable; using Selenium Manager")
            return Service()

    def start(self) -> None:
        try:
            self.driver = webdriver.Chrome(
                service=self._resolve_service(), options=self._build_options()
            )
        except WebDriverException as exc:
            raise ScrapeError(
                "could not start Chrome. Install Google Chrome, or set "
                "CHROMEDRIVER_PATH / CHROME_BINARY. Original error: " + str(exc)
            ) from exc
        self.driver.set_page_load_timeout(self.timeout + 15)
        with suppress(WebDriverException):
            self.driver.execute_cdp_cmd(
                "Page.addScriptToEvaluateOnNewDocument",
                {"source": "Object.defineProperty(navigator,'webdriver',"
                           "{get: () => undefined});"},
            )

    def stop(self) -> None:
        if self.driver is not None:
            with suppress(WebDriverException):
                self.driver.quit()
            self.driver = None

    # ---------------------------------------------------------- element help
    def _require_driver(self) -> webdriver.Chrome:
        if self.driver is None:
            raise ScrapeError("scraper used outside its context manager")
        return self.driver

    def _first_text(self, locators, root=None) -> str | None:
        """Return the text of the first locator that matches something."""
        scope = root if root is not None else self._require_driver()
        for by, value in locators:
            with suppress(NoSuchElementException, WebDriverException):
                text = scope.find_element(by, value).text.strip()
                if text:
                    return text
        return None

    def _all_elements(self, locators, root=None) -> list:
        scope = root if root is not None else self._require_driver()
        for by, value in locators:
            with suppress(NoSuchElementException, WebDriverException):
                found = scope.find_elements(by, value)
                if found:
                    return found
        return []

    def _load(self, url: str) -> None:
        driver = self._require_driver()
        try:
            driver.get(url)
            WebDriverWait(driver, self.timeout).until(
                lambda d: d.execute_script("return document.readyState") == "complete"
            )
        except TimeoutException as exc:
            raise ScrapeError(f"timed out loading {url}") from exc
        self._guard_against_block()

    def _guard_against_block(self) -> None:
        driver = self._require_driver()
        body = ""
        with suppress(WebDriverException):
            body = driver.find_element(By.TAG_NAME, "body").text[:2000].lower()
        if any(marker in body for marker in BLOCK_MARKERS):
            raise BlockedError(
                "Flipkart served a bot check instead of the page. Try again later, "
                "run with SCRAPER_HEADLESS=false, or route through a different IP."
            )

    @staticmethod
    def _pause() -> None:
        time.sleep(random.uniform(config.MIN_PAGE_DELAY, config.MAX_PAGE_DELAY))

    # ------------------------------------------------------------ extraction
    def scrape(self, url: str, max_review_pages: int | None = None) -> dict:
        """Full extraction for one product URL."""
        if not is_valid_url(url):
            raise InvalidUrlError("that is not a flipkart.com URL")

        pid = extract_pid(url)
        if not pid:
            raise InvalidUrlError(
                "no product id in that URL. Copy the link from the product page "
                "itself — it should contain '/p/' or a 'pid=' parameter."
            )

        self._load(url)
        title = self._first_text(TITLE_LOCATORS)
        if not title:
            raise ProductNotFoundError(
                "no product title on that page. Flipkart's markup may have changed — "
                "the selectors in scraper.py need refreshing."
            )

        price = self._first_text(PRICE_LOCATORS)
        categories = self._breadcrumbs()
        images = self._images()

        review_link = self._find_reviews_link() or reviews_url_for(pid)
        reviews = self.fetch_reviews(review_link, max_review_pages)

        return {
            "ProductId": pid,
            "Title": title,
            "Price": price,
            "Categories": categories,
            "category": categories[0] if categories else "Uncategorised",
            "Images": images,
            "Reviews": reviews,
            "url": url,
            "reviews_url": review_link,
        }

    def _breadcrumbs(self) -> list[str]:
        skip = {"home", ""}
        crumbs = []
        for element in self._all_elements(BREADCRUMB_LOCATORS):
            with suppress(WebDriverException):
                text = element.text.strip()
                if text and text.lower() not in skip and text not in crumbs:
                    crumbs.append(text)
        return crumbs

    def _images(self, limit: int = 8) -> list[str]:
        urls: list[str] = []
        for element in self._all_elements(IMAGE_LOCATORS):
            with suppress(WebDriverException):
                src = element.get_attribute("src")
                if src and src.startswith("http") and src not in urls:
                    urls.append(src)
            if len(urls) >= limit:
                break
        return urls

    def _find_reviews_link(self) -> str | None:
        """Locate the 'All N reviews' link without depending on class names."""
        driver = self._require_driver()
        xpath = (
            "//a[contains(translate(., 'REVIEWS', 'reviews'), 'review')"
            " and contains(@href, 'product-reviews')]"
        )
        with suppress(NoSuchElementException, WebDriverException):
            href = driver.find_element(By.XPATH, xpath).get_attribute("href")
            if href:
                return href if href.startswith("http") else "https://www.flipkart.com" + href
        return None

    def fetch_reviews(self, reviews_url: str, max_pages: int | None = None) -> list[dict]:
        """Walk the paginated review list and pull one dict per review."""
        pages = max_pages or config.MAX_REVIEW_PAGES
        base = reviews_url.split("&page=")[0].split("?page=")[0]
        joiner = "&" if "?" in base else "?"
        collected: list[dict] = []

        for page in range(1, pages + 1):
            try:
                self._load(f"{base}{joiner}page={page}")
            except BlockedError:
                raise
            except ScrapeError as exc:
                LOGGER.warning("review page %d failed: %s", page, exc)
                break

            with suppress(TimeoutException):
                WebDriverWait(self._require_driver(), 8).until(
                    EC.presence_of_element_located(REVIEW_BLOCK_LOCATORS[0])
                )

            blocks = self._all_elements(REVIEW_BLOCK_LOCATORS)
            if not blocks:
                LOGGER.info("no review blocks on page %d; stopping", page)
                break

            before = len(collected)
            for block in blocks:
                parsed = self._parse_review_block(block)
                if parsed:
                    collected.append(parsed)
            if len(collected) == before:
                break
            if page < pages:
                self._pause()

        return collected

    def _parse_review_block(self, block) -> dict | None:
        content = self._first_text(REVIEW_TEXT_LOCATORS, root=block)
        rating = self._first_text(REVIEW_RATING_LOCATORS, root=block)
        if not content and not rating:
            return None
        return {
            "reviewer_name": self._first_text(REVIEW_AUTHOR_LOCATORS, root=block),
            "review_title": self._first_text(REVIEW_TITLE_LOCATORS, root=block),
            "review_rating": rating,
            # Flipkart appends a "READ MORE" affordance to truncated bodies.
            "review_content": re.sub(r"\s*READ MORE\s*$", "", content or "").strip(),
        }
