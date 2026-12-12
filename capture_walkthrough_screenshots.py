"""
Captures the screenshots needed for the dissertation's Application Walkthrough
appendix. Requires the app already running (see RUNNING.md) and Playwright
installed:

    pip install playwright
    playwright install chromium

If home-quota is a concern (see CLAUDE.md), point the browser download at
scratch first: export PLAYWRIGHT_BROWSERS_PATH=/mnt/faster1/hvb40/playwright

Usage:
    python capture_walkthrough_screenshots.py [app_url]
"""

import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

APP_URL = sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8501"
OUT_DIR = Path("docs/walkthrough_screenshots")
OUT_DIR.mkdir(parents=True, exist_ok=True)

DIRECT_LOOKUP_QUESTION = "Who should not take Eliquis?"
UNSUPPORTED_QUESTION = "How much does a course of Eliquis treatment cost?"


def shot(page, name: str) -> None:
    path = OUT_DIR / f"{name}.png"
    page.screenshot(path=str(path), full_page=True)
    print(f"saved {path}")


def ask(page, question: str) -> None:
    chat_box = page.get_by_placeholder("Ask one question about the document...")
    chat_box.click()
    chat_box.fill(question)
    chat_box.press("Enter")


def main() -> None:
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        page = browser.new_page(viewport={"width": 1280, "height": 900})

        page.goto(APP_URL, wait_until="networkidle")
        page.wait_for_timeout(2000)
        shot(page, "01_landing_view")

        # Direct-lookup question, wait for the grounded answer + grounding indicator.
        ask(page, DIRECT_LOOKUP_QUESTION)
        page.wait_for_selector("text=Grounding check", timeout=60000)
        page.wait_for_timeout(1000)
        shot(page, "02_grounded_answer_with_grounding_indicator")

        # Expand the cited-source-excerpts panel.
        cited = page.get_by_text("Source excerpts cited in this answer", exact=False)
        if cited.count() > 0:
            cited.first.click()
            page.wait_for_timeout(500)
            shot(page, "03_source_excerpts_expanded")

        # Expand and generate the plain-language explanation.
        plain_lang = page.get_by_text("Explain in plain language", exact=False)
        if plain_lang.count() > 0:
            plain_lang.first.click()
            page.wait_for_timeout(500)
            generate_btn = page.get_by_role("button", name="Generate plain-language explanation")
            if generate_btn.count() > 0:
                generate_btn.first.click()
                page.wait_for_timeout(15000)
            shot(page, "04_plain_language_explanation")

        # Unsupported question, to capture a refusal.
        ask(page, UNSUPPORTED_QUESTION)
        page.wait_for_timeout(20000)
        shot(page, "05_refusal")

        browser.close()


if __name__ == "__main__":
    main()
