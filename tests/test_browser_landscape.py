from __future__ import annotations

from threading import Thread

import pytest
from werkzeug.serving import make_server

# What a lesson needs on the first phone-landscape screen, and what waits below it.
FIRST_SCREEN = (
    "#experience-title",
    ".hero-formula",
    "#day-display",
    "#lesson-compact-summary",
    ".lesson-landscape-numbers",
    "#start-button",
    "#experience-reference-button",
    "#return-to-menu-button",
)
BELOW_FOLD = ("#reset-button", "#theme-toggle", "#sim-speed-slider")


@pytest.fixture
def phone_page(request, dash_app, monkeypatch):
    if not request.config.getoption("--run-browser"):
        pytest.skip("Pass --run-browser after installing Playwright Chromium.")

    from playwright.sync_api import sync_playwright

    monkeypatch.setenv("IMSIM_CHEAT_UNLOCK_PASSWORD", "")
    server = make_server("127.0.0.1", 0, dash_app.server, threaded=True)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    url = f"http://127.0.0.1:{server.server_port}"
    try:
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(headless=True)

            def open_lesson(level: int, width: int, height: int):
                from playwright.sync_api import expect

                page = browser.new_page(viewport={"width": width, "height": height})
                page.goto(url, wait_until="networkidle")
                page.locator("#academy-cheat-code-button").click()
                expect(page.locator("#academy-simulator-button")).to_be_enabled()
                page.locator(f"#academy-level-{level}-button").click()
                page.locator("#lesson-intro-dismiss-button").click()
                page.locator(".lesson-landscape-numbers").wait_for(state="attached")
                page.wait_for_timeout(300)
                return page

            try:
                yield open_lesson
            finally:
                browser.close()
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def _box(page, selector: str) -> dict:
    return page.locator(selector).first.evaluate(
        """el => {
            const r = el.getBoundingClientRect();
            const shown = getComputedStyle(el).display !== 'none' && r.width > 0 && r.height > 0;
            return {top: r.top, bottom: r.bottom, left: r.left, right: r.right, shown};
        }"""
    )


def _assert_on_first_screen(page, selector: str, width: int, height: int) -> None:
    box = _box(page, selector)
    assert box["shown"], selector
    assert box["top"] >= 0 and box["bottom"] <= height + 0.5, (selector, box)
    assert box["left"] >= 0 and box["right"] <= width + 0.5, (selector, box)


@pytest.mark.parametrize(("width", "height"), [(844, 390), (667, 375), (932, 430)])
@pytest.mark.parametrize(("level", "lead"), [(2, "#graph-panel"), (13, "#graph-panel")])
def test_landscape_lesson_fits_essentials_on_first_screen(phone_page, level, lead, width, height):
    page = phone_page(level, width, height)

    for selector in (*FIRST_SCREEN, lead, "#guided-po-wrap"):
        _assert_on_first_screen(page, selector, width, height)

    start, order = _box(page, "#start-button"), _box(page, "#po-button")
    assert start["right"] <= order["left"], "Start and the order action overlap"

    headers = page.locator(".lesson-landscape-numbers th").all_inner_texts()
    assert "PNA" in headers and "OP" in headers

    for selector in BELOW_FOLD:
        assert _box(page, selector)["top"] >= height, selector

    assert page.evaluate("document.documentElement.scrollWidth") <= width


def test_landscape_lesson_without_chart_leads_with_numbers(phone_page):
    page = phone_page(4, 844, 390)

    for selector in (*FIRST_SCREEN, "#service-panel"):
        _assert_on_first_screen(page, selector, 844, 390)
    _assert_on_first_screen(page, ".hero-summary", 844, 390)


@pytest.mark.parametrize("level", [1, 2, 4, 15])
def test_landscape_lists_items_once_under_a_title(phone_page, level):
    page = phone_page(level, 844, 390)

    assert page.locator(".lesson-landscape-numbers caption").inner_text() == "Inventory"
    assert page.locator("#inventory-panel").is_hidden()
    # Lessons 1 and 2 have nothing to add to the table, so no empty snapshot is left behind.
    snapshot = page.locator("#lesson-snapshot-disclosure")
    assert snapshot.is_hidden() if level < 3 else snapshot.is_visible()

    page.set_viewport_size({"width": 390, "height": 844})
    page.locator("#inventory-table-grid .ag-row").first.wait_for(state="visible")
    assert page.locator(".lesson-landscape-numbers").is_hidden()


def _font_size(page, selector):
    return page.locator(selector).first.evaluate("e => parseFloat(getComputedStyle(e).fontSize)")


@pytest.mark.parametrize("level", [4, 10])
def test_phone_snapshot_title_stays_below_the_titles_around_it(phone_page, level):
    page = phone_page(level, 390, 844)
    page.locator("#lesson-snapshot-disclosure > summary").click()
    snapshot = "#lesson-snapshot-disclosure .panel-title"
    label = "#lesson-snapshot-disclosure .panel-title-small"

    assert _font_size(page, label) < _font_size(page, snapshot)
    assert _font_size(page, snapshot) < _font_size(page, "#inventory-panel .panel-title")
    assert _font_size(page, snapshot) < _font_size(page, "#experience-title")

    for width, height in ((920, 520), (844, 390)):
        page.set_viewport_size({"width": width, "height": height})
        page.locator(".lesson-landscape-numbers").wait_for(state="visible")
        assert _font_size(page, label) < _font_size(page, snapshot)
        assert _font_size(page, snapshot) <= _font_size(page, ".lesson-numbers-table caption")
        assert _font_size(page, snapshot) < _font_size(page, "#experience-title")

    # Desktop keeps the snapshot title level with the other card titles.
    page.set_viewport_size({"width": 1440, "height": 900})
    page.locator("#inventory-panel").wait_for(state="visible")
    assert _font_size(page, snapshot) == _font_size(page, "#inventory-panel .panel-title")


@pytest.mark.parametrize("level", [1, 2, 4, 10])
def test_narrow_snapshot_tables_list_label_and_value_rows(phone_page, level):
    page = phone_page(level, 390, 844)
    page.locator("#lesson-snapshot-disclosure > summary").click()

    sizes = [(360, 740), (390, 844), (430, 932)]
    if level > 2:  # Phone landscape hides the snapshots of lessons 1 and 2.
        sizes += [(667, 375), (844, 390)]
    for width, height in sizes:
        page.set_viewport_size({"width": width, "height": height})
        page.wait_for_timeout(100)
        rows = page.locator("#lesson-snapshot-disclosure table").evaluate_all(
            """tables => tables.flatMap(table => {
                const values = [...table.querySelectorAll("td")];
                return [...table.querySelectorAll("th")].map((label, i) => {
                    const l = label.getBoundingClientRect(), v = values[i].getBoundingClientRect();
                    return {label: label.innerText, height: l.height, top: l.top - v.top,
                            gap: v.left - l.right};
                });
            })"""
        )
        assert rows
        for row in rows:
            assert row["height"] < 34, (width, row)  # One line, so no split words.
            assert abs(row["top"]) < 1 and row["gap"] >= -0.5, (width, row)
        assert page.evaluate("document.documentElement.scrollWidth") <= width

    page.set_viewport_size({"width": 1440, "height": 900})
    page.wait_for_timeout(100)
    table = page.locator("#lesson-snapshot-disclosure table").first
    assert table.evaluate("e => getComputedStyle(e).display") == "table"


@pytest.mark.parametrize(("width", "height"), [(1440, 900), (820, 1100), (390, 844), (920, 520)])
def test_snapshot_title_lines_up_with_its_hint(phone_page, width, height):
    page = phone_page(4, width, height)
    title = _box(page, "#lesson-snapshot-disclosure .panel-title")
    hint = _box(page, "#lesson-snapshot-disclosure .lesson-disclosure-hint")

    assert (title["top"] + title["bottom"]) == pytest.approx(hint["top"] + hint["bottom"], abs=2)


@pytest.mark.parametrize(("width", "height"), [(568, 320), (844, 390), (920, 520)])
def test_landscape_secondary_controls_look_like_buttons(phone_page, width, height):
    page = phone_page(10, width, height)
    reference, back, reset, theme = (
        "#experience-reference-button",
        "#return-to-menu-button",
        "#reset-button",
        "#theme-toggle",
    )

    page.keyboard.press("Tab")  # Keyboard use, so focus() below shows the focus ring.
    for selector in (reference, back, reset, theme):
        button = page.locator(selector)
        box = _box(page, selector)
        assert box["bottom"] - box["top"] >= 32, selector
        assert button.evaluate("e => e.scrollWidth <= e.clientWidth"), selector
        border = button.evaluate(
            "e => [getComputedStyle(e).borderTopWidth, getComputedStyle(e).borderTopStyle]"
        )
        assert border == ["1px", "solid"], selector
        button.focus()
        assert button.evaluate("e => getComputedStyle(e).boxShadow") != "none", selector

    # Reference and Return sit side by side, clear of the title.
    assert _box(page, "#experience-title")["right"] <= _box(page, reference)["left"]
    assert _box(page, reference)["right"] < _box(page, back)["left"]

    # Restart and the theme button fill the rail in two equal columns.
    rail = _box(page, ".session-speed-block")
    left, right = _box(page, reset), _box(page, theme)
    assert left["left"] == pytest.approx(rail["left"], abs=1)
    assert right["right"] == pytest.approx(rail["right"], abs=1)
    assert left["right"] - left["left"] == pytest.approx(right["right"] - right["left"], abs=1)
    assert 4 <= right["left"] - left["right"] <= 12


def test_landscape_hidden_controls_stay_reachable(phone_page):
    page = phone_page(2, 844, 390)

    for selector in BELOW_FOLD:
        locator = page.locator(selector).first
        locator.scroll_into_view_if_needed()
        assert locator.is_visible(), selector


def test_portrait_keeps_the_stacked_lesson(phone_page):
    page = phone_page(2, 390, 844)

    assert page.locator(".lesson-landscape-numbers").is_hidden()
    assert page.locator("#inventory-table-grid").is_visible()
