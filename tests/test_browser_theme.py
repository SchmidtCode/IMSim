from __future__ import annotations

import re
from threading import Thread

import pytest
from werkzeug.serving import make_server

DARK = re.compile(r"\btheme-dark\b")
LIGHT = re.compile(r"\btheme-light\b")


@pytest.fixture
def themed_browser(request, dash_app):
    if not request.config.getoption("--run-browser"):
        pytest.skip("Pass --run-browser after installing Playwright Chromium.")

    from playwright.sync_api import sync_playwright

    server = make_server("127.0.0.1", 0, dash_app.server, threaded=True)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    errors: list[str] = []
    try:
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(headless=True)

            def open_page(color_scheme: str, *, init_script: str | None = None):
                context = browser.new_context(color_scheme=color_scheme)
                page = context.new_page()
                page.on("pageerror", lambda error: errors.append(str(error)))
                if init_script:
                    page.add_init_script(init_script)
                return page

            try:
                yield open_page, f"http://127.0.0.1:{server.server_port}", errors
            finally:
                browser.close()
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_first_visit_follows_the_system_theme(themed_browser):
    from playwright.sync_api import expect

    open_page, url, errors = themed_browser
    page = open_page("dark")
    page.goto(url, wait_until="networkidle")

    expect(page.locator("#app-theme")).to_have_class(DARK)
    expect(page.locator("#academy-theme-toggle")).to_have_text(re.compile("Light Mode"))
    page.emulate_media(color_scheme="light")
    expect(page.locator("#app-theme")).to_have_class(LIGHT)
    assert errors == []


def test_chosen_theme_is_restored_on_the_next_visit(themed_browser):
    from playwright.sync_api import expect

    open_page, url, errors = themed_browser
    page = open_page("light")
    page.goto(url, wait_until="networkidle")
    page.locator("#academy-theme-toggle").click()
    expect(page.locator("#app-theme")).to_have_class(DARK)

    page.emulate_media(color_scheme="light")
    page.reload(wait_until="networkidle")

    expect(page.locator("#app-theme")).to_have_class(DARK)
    assert page.evaluate("document.documentElement.dataset.imsimTheme") == "dark"
    assert errors == []


@pytest.mark.parametrize(
    ("saved", "system", "expected"),
    [('"dark"', "light", DARK), ('"light"', "dark", DARK), ('"light"', "light", LIGHT)],
)
def test_theme_saved_before_preferences_existed(themed_browser, saved, system, expected):
    from playwright.sync_api import expect

    open_page, url, errors = themed_browser
    # Older versions saved "light" by default, so only a saved "dark" was a real choice.
    page = open_page(system, init_script=f"localStorage.setItem('theme-store', {saved!r})")
    page.goto(url, wait_until="networkidle")

    expect(page.locator("#app-theme")).to_have_class(expected)
    assert errors == []


def test_dark_alerts_keep_their_tone(themed_browser):
    """Issue #93: dark mode painted every alert the same color.

    Unlocking the Academy shows a success alert on the menu. In dark mode it must
    use the success tone, not the neutral card surface that every alert shared.
    """
    from playwright.sync_api import expect

    open_page, url, errors = themed_browser
    page = open_page("dark")
    page.goto(url, wait_until="networkidle")
    expect(page.locator("#app-theme")).to_have_class(DARK)
    page.locator("#academy-cheat-code-button").click()
    alert = page.locator("#academy-result-banner .alert")
    expect(alert).to_have_class(re.compile(r"\balert-success\b"))
    colors = page.evaluate(
        """() => {
            const alert = document.querySelector('#academy-result-banner .alert');
            const root = getComputedStyle(document.querySelector('#app-theme'));
            const probe = document.createElement('div');
            probe.style.color = root.getPropertyValue('--imsim-alert-success-bg');
            document.body.append(probe);
            const expected = getComputedStyle(probe).color;
            probe.remove();
            return {
                background: getComputedStyle(alert).backgroundColor,
                expected,
                neutral: getComputedStyle(document.querySelector('.card')).backgroundColor,
            };
        }"""
    )
    assert colors["background"] == colors["expected"], colors
    assert colors["background"] != colors["neutral"], colors
    assert errors == []
