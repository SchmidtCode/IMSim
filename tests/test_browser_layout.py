from __future__ import annotations

import json
import re
from threading import Thread

import pytest
from werkzeug.serving import make_server


def _measure_all(page, selector: str, measure: str):
    """Run ``measure(elements)`` on the nodes currently matching ``selector``.

    ``Locator.evaluate_all`` resolves the selector and runs the function in two
    separate protocol calls. Dash can replace those nodes in between (callbacks
    re-render the academy cards and lesson panels after load), which hands the
    function detached nodes whose ``parentElement`` is null. Querying inside the
    same function keeps the query and measurement in one browser turn, and
    waiting for a match avoids measuring before Dash has rendered anything.
    """
    return page.wait_for_function(
        f"""() => {{
            const elements = [...document.querySelectorAll({json.dumps(selector)})];
            return elements.length > 0 && {{value: ({measure})(elements)}};
        }}"""
    ).json_value()["value"]


@pytest.fixture
def browser_page(request, dash_app, monkeypatch):
    if not request.config.getoption("--run-browser"):
        pytest.skip("Pass --run-browser after installing Playwright Chromium.")

    from playwright.sync_api import sync_playwright

    monkeypatch.setenv("IMSIM_CHEAT_UNLOCK_PASSWORD", "")
    server = make_server("127.0.0.1", 0, dash_app.server, threaded=True)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    url = f"http://127.0.0.1:{server.server_port}"
    errors = []
    try:
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(headless=True)
            page = browser.new_page(viewport={"width": 1440, "height": 1000})
            page.on("pageerror", lambda error: errors.append(str(error)))
            page.on(
                "console",
                lambda message: (
                    errors.append(message.text)
                    if message.type == "error" and "ID not found in layout" in message.text
                    else None
                ),
            )
            page.on(
                "response",
                lambda response: (
                    errors.append(f"HTTP {response.status}: {response.url}")
                    if response.url.startswith(url) and response.status >= 500
                    else None
                ),
            )
            try:
                yield page, url, errors
            finally:
                browser.close()
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_initial_layout_has_no_missing_callback_targets(browser_page):
    page, url, errors = browser_page
    page.goto(url, wait_until="networkidle")
    page.locator("#academy-level-1-button").wait_for(state="visible")

    assert page.locator("#inventory-table-grid").count() == 0
    assert errors == []


def _switch_to_dark_grid(page):
    """Toggle the theme and wait for the dashboard re-render it triggers.

    The grid takes its dark colors from imsim.css as soon as the theme class flips,
    but the dashboard callback also re-renders the grid for the new theme. Waiting
    for that response keeps later grid measurements off nodes about to be replaced.
    """
    from playwright.sync_api import expect

    def is_dashboard_render(response):
        if "_dash-update-component" not in response.url:
            return False
        request = response.request
        # The dashboard callback gzips its request (compress_payload), which hides
        # the body here. With the simulator paused it's the only gzipped callback.
        if request.headers.get("content-encoding") == "gzip":
            return True
        return "inventory-table-shell" in (request.post_data or "")

    with page.expect_response(is_dashboard_render):
        page.locator("#theme-toggle").click()
    expect(page.locator("#inventory-table-grid .ag-root-wrapper")).to_have_css(
        "background-color", "rgba(18, 31, 49, 0.96)"
    )


def _callback_body(request) -> dict:
    """Decode a Dash callback request, including ones gzipped by compress_payload."""
    import gzip

    raw = request.get_data()
    if "gzip" in request.headers.get("Content-Encoding", ""):
        raw = gzip.decompress(raw)
    try:
        return json.loads(raw or b"{}")
    except ValueError:
        return {}


def _unlock_academy(page):
    from playwright.sync_api import expect

    page.locator("#academy-cheat-code-button").click()
    # Unlocking replaces the lesson buttons. Wait for that render before clicking one.
    expect(page.locator("#academy-simulator-button")).to_be_enabled()


def test_first_lesson_opens_after_academy_unlock_refresh(browser_page, dash_app):
    from time import sleep

    from flask import request
    from playwright.sync_api import expect

    page, url, errors = browser_page
    delayed_responses = []

    @dash_app.server.after_request
    def delay_unlocked_menu(response):
        if request.path == "/_dash-update-component" and response.is_json:
            data = response.get_json().get("response", {})
            if (
                data.get("academy-simulator-button", {}).get("disabled") is False
                and data.get("academy-menu-shell", {}).get("style") == {}
            ):
                # Keep the unlock refresh in flight during a slower mouse click.
                sleep(0.15)
                delayed_responses.append(True)
        return response

    page.set_viewport_size({"width": 820, "height": 900})
    page.goto(url, wait_until="networkidle")
    _unlock_academy(page)
    page.locator("#academy-level-1-button").click(delay=500)
    expect(page.locator("#lesson-intro-dismiss-button")).to_be_visible()
    assert delayed_responses
    assert errors == []


def _assert_grid_readable(page):
    """Wait for a visible, fully faded-in inventory grid and measure its rows.

    Opening a lesson or switching theme rebuilds the grid, and dismissing the
    lesson intro can rebuild it again a moment later. A handle taken before the
    last rebuild is detached by the time it's scrolled or measured, so the
    query, scroll and measurement all run in one browser turn.
    """
    sizes = page.wait_for_function(
        """() => {
            const grid = document.querySelector('#inventory-table-grid');
            const row = grid && grid.querySelector('.ag-center-cols-container .ag-row');
            const header = grid && grid.querySelector('.ag-header');
            if (!row || !header || getComputedStyle(grid).opacity !== '1') return false;
            // Bootstrap turns on smooth scrolling; scroll instantly so later
            // measurements don't land mid-animation.
            grid.scrollIntoView({block: 'nearest', behavior: 'instant'});
            const rowHeight = row.getBoundingClientRect().height;
            if (rowHeight === 0) return false;
            return {value: {rowHeight, headerHeight: header.getBoundingClientRect().height}};
        }"""
    ).json_value()["value"]
    assert sizes["rowHeight"] >= 28, sizes
    assert sizes["headerHeight"] >= 28, sizes


@pytest.mark.parametrize("width", [390, 1440])
def test_planner_grid_has_readable_rows_and_headers(browser_page, width):
    page, url, errors = browser_page
    page.set_viewport_size({"width": width, "height": 844})
    page.goto(url, wait_until="networkidle")
    _unlock_academy(page)
    page.locator("#academy-simulator-button").click()
    _assert_grid_readable(page)

    from playwright.sync_api import expect

    _switch_to_dark_grid(page)
    _assert_grid_readable(page)

    page.get_by_text("Last 30 days", exact=True).click()
    initial_day = page.locator("#day-display").inner_text()
    page.locator("#start-button").click()
    expect(page.locator("#day-display")).not_to_have_text(initial_day, timeout=10000)
    page.locator("#start-button").click()
    expect(page.locator("#start-button")).to_have_text("Resume Simulation")
    expect(page.locator(".fill-rolling")).to_be_visible()

    page.locator("#simulator-return-button").click()
    expect(page.locator("#academy-menu-shell")).to_be_visible()
    page.locator("#academy-level-2-button").click()
    page.locator("#lesson-intro-dismiss-button").click()
    _assert_grid_readable(page)
    assert errors == []


def test_simulator_inventory_grid_survives_day_ticks(browser_page):
    """Day ticks swap row data into the mounted grid instead of remounting it.

    A remount paints a frame at default column widths with a horizontal scrollbar
    before sizeToFit settles, which shows up as a flash on every simulated day.
    The full simulator column set can overflow the grid, so a steady horizontal
    scroller is expected; what must not happen is any change to it during a tick.
    The Service, Costs, and Sales cards and the signal map's y scale must hold too.
    """
    from playwright.sync_api import expect

    page, url, errors = browser_page
    page.set_viewport_size({"width": 1440, "height": 1000})
    page.goto(url, wait_until="networkidle")
    _unlock_academy(page)
    page.locator("#academy-simulator-button").click()
    page.locator("#inventory-table-grid .ag-center-cols-container .ag-row").first.wait_for()
    layout_signature = """() => {
        const grid = document.querySelector('#inventory-table-grid');
        const bar = grid?.querySelector('.ag-body-horizontal-scroll');
        const columns = grid?.querySelector('.ag-center-cols-container');
        const insights = document.querySelector('.dashboard-insights-row');
        const plot = document.querySelector('#inventory-graph .js-plotly-plot');
        const yRange = plot?._fullLayout?.yaxis?.range;
        if (!bar || !columns || !insights || !yRange) return 'missing';
        return [
            bar.className,
            bar.checkVisibility(),
            Math.round(bar.getBoundingClientRect().height),
            Math.round(columns.getBoundingClientRect().width),
            // Service, Costs, and Sales sit above the grid; a height change there
            // shifts the whole page on every tick.
            Math.round(insights.getBoundingClientRect().height),
            // The signal map keeps a fixed y window unless points leave it.
            yRange.map(Math.round).join(':'),
        ].join('|');
    }"""
    # AG Grid finishes sizing a moment after the first rows paint; wait for it to settle.
    page.wait_for_function(
        f"""() => {{
            const now = ({layout_signature})();
            const settled = now === window.__imsimLastSignature;
            window.__imsimLastSignature = now;
            return settled;
        }}""",
        polling=300,
    )
    page.evaluate(
        f"""() => {{
            const signature = {layout_signature};
            const grid = document.querySelector('#inventory-table-grid');
            grid.dataset.tickProbe = 'mounted';
            window.__imsimGridRows = grid.querySelector('.ag-body').textContent;
            window.__imsimBaseline = signature();
            window.__imsimLayoutChanges = [];
            const sample = () => {{
                const now = signature();
                if (now !== window.__imsimBaseline) window.__imsimLayoutChanges.push(now);
                window.__imsimScrollProbe = requestAnimationFrame(sample);
            }};
            sample();
        }}"""
    )

    initial_day = page.locator("#day-display").inner_text()
    page.locator("#start-button").click()
    expect(page.locator("#day-display")).not_to_have_text(initial_day, timeout=10000)
    # Let a few more ticks land so the probe sees several refreshes.
    page.wait_for_function(
        """() => document.querySelector('#inventory-table-grid .ag-body')
            ?.textContent !== window.__imsimGridRows""",
        timeout=10000,
    )
    page.wait_for_timeout(2500)
    page.locator("#start-button").click()
    expect(page.locator("#start-button")).to_have_text("Resume Simulation")

    probe = page.evaluate(
        """() => {
            cancelAnimationFrame(window.__imsimScrollProbe);
            return {
                sameGrid:
                    document.querySelector('#inventory-table-grid')?.dataset.tickProbe ===
                    'mounted',
                layoutChanges: [...new Set(window.__imsimLayoutChanges)],
            };
        }"""
    )
    assert probe == {"sameGrid": True, "layoutChanges": []}
    assert errors == []


def test_day_ticks_update_inventory_rows_in_place(browser_page):
    """Rows keep their DOM nodes across ticks; only the changed cell values move.

    The grid has stable row ids, so a new day's rowData updates existing rows
    instead of rebuilding them, which keeps hover, focus and selection steady.
    """
    from playwright.sync_api import expect

    page, url, errors = browser_page
    page.set_viewport_size({"width": 1440, "height": 1000})
    page.goto(url, wait_until="networkidle")
    _unlock_academy(page)
    page.locator("#academy-simulator-button").click()
    first_row = page.locator('#inventory-table-grid .ag-center-cols-container .ag-row[row-id="1"]')
    first_row.wait_for()
    page.wait_for_timeout(500)
    page.evaluate(
        """() => {
            const grid = document.querySelector('#inventory-table-grid');
            const row = grid.querySelector('.ag-center-cols-container .ag-row[row-id="1"]');
            row.dataset.tickProbe = 'kept';
            window.__imsimRowsBefore = grid.querySelector('.ag-body').textContent;
        }"""
    )
    initial_day = page.locator("#day-display").inner_text()
    page.locator("#start-button").click()
    expect(page.locator("#day-display")).not_to_have_text(initial_day, timeout=10000)
    page.wait_for_function(
        """() => document.querySelector('#inventory-table-grid .ag-body')
            ?.textContent !== window.__imsimRowsBefore""",
        timeout=10000,
    )
    page.locator("#start-button").click()
    expect(page.locator("#start-button")).to_have_text("Resume Simulation")
    expect(first_row).to_have_attribute("data-tick-probe", "kept")
    assert errors == []


def test_simulator_grid_fills_its_page_after_a_lesson(browser_page):
    """Leaving a lesson for the simulator must not keep the lesson grid's height.

    Lessons use an auto-height grid; the simulator uses a fixed height with an
    automatic page size. If the grid is updated in place instead of remounted,
    AG Grid keeps the lesson's short body and pages six items three at a time.
    """
    from playwright.sync_api import expect

    page, url, errors = browser_page
    page.set_viewport_size({"width": 1440, "height": 900})
    page.goto(url, wait_until="networkidle")
    page.locator("#academy-up-next").click()
    page.locator("#lesson-intro-dismiss-button").click()
    page.locator("#return-to-menu-button").click()
    _unlock_academy(page)
    page.locator("#academy-simulator-button").click()
    grid = page.locator("#inventory-table-grid")
    grid.locator(".ag-center-cols-container .ag-row").first.wait_for()
    expect(grid.locator(".ag-paging-row-summary-panel")).to_have_text(re.compile(r"1 to 6 of 6"))
    expect(grid.locator(".ag-center-cols-container .ag-row")).to_have_count(6)
    assert errors == []


@pytest.mark.parametrize("width,height", [(390, 844), (820, 844), (1440, 844), (1440, 1000)])
def test_github_card_stays_in_viewport_when_scrolling(browser_page, width, height):
    page, url, errors = browser_page
    page.set_viewport_size({"width": width, "height": height})
    page.goto(url, wait_until="networkidle")
    card = page.locator("#gh-footer .footer-card")
    page.locator("#gh-footer-show").click()
    card.wait_for(state="visible")
    before = card.bounding_box()
    assert before["x"] >= 0, before
    assert before["x"] + before["width"] <= width, before
    assert 0 < height - before["y"] - before["height"] <= 32, before
    page.evaluate("window.scrollTo(0, 500)")
    after = card.bounding_box()
    assert abs(after["y"] - before["y"]) <= 1, (before, after)
    card.get_by_role("link", name="GitHub").click(trial=True)
    page.locator("#gh-footer-hide").click()
    from playwright.sync_api import expect

    expect(page.locator("#gh-footer .footer-card")).not_to_be_visible()
    assert errors == []


@pytest.mark.parametrize("width", [390, 820])
def test_lesson_two_cards_have_space_when_stacked(browser_page, width):
    page, url, errors = browser_page
    page.set_viewport_size({"width": width, "height": 844})
    page.goto(url, wait_until="networkidle")
    _unlock_academy(page)
    page.locator("#academy-level-2-button").click()
    page.locator("#lesson-intro-dismiss-button").click()
    _assert_grid_readable(page)

    _switch_to_dark_grid(page)
    _assert_grid_readable(page)
    cards = {
        name: page.locator(f"#{name}-panel > .card").bounding_box()
        for name in ["actions", "session", "graph", "inventory", "service"]
    }
    gaps = {
        f"{above}-{below}": cards[below]["y"] - cards[above]["y"] - cards[above]["height"]
        for above, below in [
            ("actions", "session"),
            ("graph", "inventory"),
            ("inventory", "service"),
        ]
    }
    assert all(gap >= 8 for gap in gaps.values()), gaps
    assert errors == []


def _set_width(page, width: int, height: int) -> None:
    """Resize the viewport and wait two frames so the new layout is in place."""
    page.set_viewport_size({"width": width, "height": height})
    page.evaluate("() => new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)))")


# Lesson layout is pure CSS (no script reads the window size), so each lesson is
# opened once and checked at every width by resizing in place. Reopening all 19
# lessons for each width took about eight minutes of the browser suite.
LESSON_LAYOUT_WIDTHS = [390, 570, 590, 820, 1100, 1199]
LESSON_INTRO_WIDTHS = [320, 390, 575, 576, 820, 1440]


def test_lessons_use_available_width_and_keep_snapshot_below_inventory(browser_page):
    from playwright.sync_api import expect

    page, url, errors = browser_page
    page.set_viewport_size({"width": LESSON_LAYOUT_WIDTHS[0], "height": 900})
    page.goto(url, wait_until="networkidle")
    _unlock_academy(page)
    for level in range(1, 20):
        page.locator(f"#academy-level-{level}-button").click()
        page.locator("#lesson-intro-dismiss-button").click()
        expect(page.locator("#dashboard-shell")).to_have_class(
            re.compile(rf"\blesson-level-{level}\b")
        )
        for width in LESSON_LAYOUT_WIDTHS:
            _set_width(page, width, 900)
            cards = _measure_all(
                page,
                ".dashboard-panel > .card",
                """elements => Object.fromEntries(elements
                    .filter(e => e.getBoundingClientRect().height > 0)
                    .map(e => { const r = e.getBoundingClientRect();
                        return [e.parentElement.id,
                            {x: r.x, y: r.y, width: r.width, bottom: r.bottom}]; }))""",
            )
            context = (level, width, cards)
            main_width = page.locator(".dashboard-main-column").bounding_box()["width"]
            for name in ["inventory-panel", "service-panel"]:
                if name in cards:
                    assert abs(cards[name]["width"] - main_width) <= 2, context
            assert "inventory-panel" in cards, context
            gap = cards["service-panel"]["y"] - cards["inventory-panel"]["bottom"]
            assert gap >= 8, context
            if "costs-panel" in cards and "sales-panel" in cards:
                costs, sales = cards["costs-panel"], cards["sales-panel"]
                if width >= 768:
                    assert abs(costs["y"] - sales["y"]) <= 1, context
                    assert sales["x"] - costs["x"] - costs["width"] >= 8, context
                else:
                    assert sales["y"] - costs["bottom"] >= 8, context
            ordered = sorted(cards.values(), key=lambda card: (card["y"], card["x"]))
            for above, below in zip(ordered, ordered[1:], strict=False):
                if abs(above["y"] - below["y"]) > 1:
                    assert below["y"] - above["bottom"] >= 8, context
        page.locator("#return-to-menu-button").click()
        expect(page.locator("#academy-menu-shell")).to_be_visible()
    assert errors == []


# Lesson 9 has the narrowest snapshot on desktop.
@pytest.mark.parametrize(
    ("level", "width"),
    [(14, 576), (14, 820), (9, 1200), (14, 1200), (14, 1280), (14, 1366), (9, 1440), (14, 1440)],
)
def test_expanded_lesson_snapshot_headers_fit(browser_page, level, width):
    from playwright.sync_api import expect

    page, url, errors = browser_page
    page.set_viewport_size({"width": width, "height": 900})
    page.goto(url, wait_until="networkidle")
    _unlock_academy(page)
    page.locator(f"#academy-level-{level}-button").click()
    page.locator("#lesson-intro-dismiss-button").click()
    page.locator("#lesson-snapshot-disclosure summary").click()
    expect(page.locator("#lesson-snapshot-disclosure")).to_have_attribute("open", "")
    overflowing = _measure_all(
        page,
        "#service-panel th",
        """headers => headers.filter(h => h.scrollWidth > h.clientWidth + 1)
            .map(h => h.textContent)""",
    )
    assert overflowing == []
    assert errors == []


def test_hidden_github_card_can_be_restored_after_reload(browser_page):
    from playwright.sync_api import expect

    page, url, errors = browser_page
    page.goto(url, wait_until="networkidle")
    page.locator("#gh-footer-show").click()
    page.locator("#gh-footer-hide").click()
    expect(page.locator("#gh-footer .footer-card")).not_to_be_visible()
    page.reload(wait_until="networkidle")
    expect(page.locator("#gh-footer .footer-card")).not_to_be_visible()
    page.get_by_role("button", name="Show GitHub card").click(timeout=3000)
    expect(page.locator("#gh-footer .footer-card")).to_be_visible()
    page.reload(wait_until="networkidle")
    expect(page.locator("#gh-footer .footer-card")).to_be_visible()
    assert errors == []


@pytest.mark.parametrize("width", [590, 768, 800, 990, 1440])
def test_simulator_metric_rows_stay_inside_cards(browser_page, width):
    page, url, errors = browser_page
    page.set_viewport_size({"width": width, "height": 900})
    page.goto(url, wait_until="networkidle")
    _unlock_academy(page)
    page.locator("#academy-simulator-button").click()
    # Dash may replace the card children after the simulator becomes visible.
    # Query and measure the current nodes in one browser turn, without a stale handle.
    problems = page.wait_for_function(
        """() => {
            const panels = ['#service-panel', '#costs-panel', '#sales-panel'];
            const problems = [];
            for (const panel of panels) {
                const card = document.querySelector(`${panel} > .card`);
                const rows = card ? [...card.querySelectorAll('.stat-row')] : [];
                if (!rows.length || !rows[0].checkVisibility()) return false;
                const cardBox = card.getBoundingClientRect();
                for (const row of rows) {
                    const box = row.getBoundingClientRect();
                    const value = row.querySelector('dd').getBoundingClientRect();
                    const lineHeight = parseFloat(getComputedStyle(row).lineHeight);
                    if (value.right > cardBox.right + 0.5 || value.height > lineHeight * 1.5) {
                        problems.push(`${panel}: ${row.innerText}`);
                    }
                }
            }
            return {value: problems};
        }"""
    ).json_value()["value"]
    assert problems == []
    assert errors == []


@pytest.mark.parametrize("width", [390, 570, 575, 590])
def test_academy_cards_and_actions_fit_their_containers(browser_page, width):
    page, url, errors = browser_page
    page.set_viewport_size({"width": width, "height": 900})
    page.goto(url, wait_until="networkidle")
    overflowing = _measure_all(
        page,
        "#academy-menu-shell .metric-card, "
        "#academy-menu-shell .academy-card .imsim-button, "
        "#academy-menu-shell .academy-card-formula",
        """elements => elements.filter(e => {
            const bounds = e.getBoundingClientRect();
            const parent = e.parentElement.getBoundingClientRect();
            return bounds.right > parent.right + 1 || bounds.left < parent.left - 1;
        }).map(e => e.textContent)""",
    )
    assert overflowing == []
    assert errors == []


def test_lesson_intro_formulas_fit_the_tutorial_card(browser_page):
    from playwright.sync_api import expect

    page, url, errors = browser_page
    page.set_viewport_size({"width": LESSON_INTRO_WIDTHS[0], "height": 844})
    page.goto(url, wait_until="networkidle")
    _unlock_academy(page)
    for level in range(1, 20):
        page.locator(f"#academy-level-{level}-button").click()
        modal = page.locator("#lesson-intro-modal")
        expect(modal, f"Lesson {level}").to_be_visible()
        formulas = modal.locator(".lesson-formula-chip")
        expect(formulas.first).to_be_visible()
        for width in LESSON_INTRO_WIDTHS:
            _set_width(page, width, 844)
            overflowing = _measure_all(
                page,
                "#lesson-intro-modal .lesson-formula-chip",
                """elements => elements.filter(e => {
                    const bounds = e.getBoundingClientRect();
                    const parent = e.parentElement.getBoundingClientRect();
                    const style = getComputedStyle(e.parentElement);
                    return bounds.right > parent.right - parseFloat(style.paddingRight) + 1
                        || bounds.left < parent.left + parseFloat(style.paddingLeft) - 1
                        || e.scrollWidth > e.clientWidth + 1;
                }).map(e => ({text: e.textContent, width: e.getBoundingClientRect().width}))""",
            )
            assert overflowing == [], (level, width, overflowing)
        page.locator("#lesson-intro-dismiss-button").click()
        expect(modal).not_to_be_visible()
        page.locator("#return-to-menu-button").click()
        expect(page.locator("#academy-menu-shell")).to_be_visible()
    assert errors == []


@pytest.mark.parametrize("width", [320, 390, 767])
def test_mobile_github_restore_button_follows_page_content(browser_page, width):
    from playwright.sync_api import expect

    page, url, errors = browser_page
    page.set_viewport_size({"width": width, "height": 844})
    page.goto(url, wait_until="networkidle")
    _unlock_academy(page)
    restore = page.get_by_role("button", name="Show GitHub card")
    expect(restore).to_be_visible()

    for view in ["academy", "lesson", "simulator"]:
        if view == "lesson":
            page.locator("#academy-level-14-button").click()
            page.locator("#lesson-intro-dismiss-button").click()
            expect(page.locator("#lesson-intro-modal")).not_to_be_visible()
        elif view == "simulator":
            page.locator("#return-to-menu-button").click()
            page.locator("#academy-simulator-button").click()
        shell_id = "academy-menu-shell" if view == "academy" else "dashboard-shell"
        bounds = page.evaluate(
            """shellId => ({
                content: document.getElementById(shellId).getBoundingClientRect().toJSON(),
                button: document.getElementById('gh-footer-show')
                    .getBoundingClientRect().toJSON()
            })""",
            shell_id,
        )
        assert bounds["button"]["top"] >= bounds["content"]["bottom"], (view, bounds)
        assert 0 <= bounds["button"]["left"] < bounds["button"]["right"] <= width, bounds
        restore.scroll_into_view_if_needed()
        restore.click(trial=True)

    page.reload(wait_until="networkidle")
    expect(page.locator("#gh-footer .footer-card")).not_to_be_visible()
    restore.click()
    expect(page.locator("#gh-footer .footer-card")).to_be_visible()
    expect(restore).not_to_be_visible()
    page.reload(wait_until="networkidle")
    expect(page.locator("#gh-footer .footer-card")).to_be_visible()
    assert errors == []


@pytest.mark.parametrize("width", [390, 1440])
def test_completed_lesson_opens_next_lesson(browser_page, dash_app, width):
    from threading import Event

    from flask import request
    from playwright.sync_api import expect

    completion_delayed = Event()
    overlapping_tick = Event()

    def is_tick_request():
        if request.path != "/_dash-update-component":
            return False
        return "tick-request.data" in _callback_body(request).get("changedPropIds", [])

    # The browser's clock sends one tick at a time, so a newer tick only arrives
    # once the delayed one has gone unanswered long enough to count as lost.
    @dash_app.server.before_request
    def note_overlapping_tick():
        if is_tick_request() and completion_delayed.is_set():
            overlapping_tick.set()

    @dash_app.server.after_request
    def delay_lesson_completion(response):
        if not is_tick_request() or completion_delayed.is_set():
            return response
        if response.is_json:
            data = response.get_json().get("response", {})
            if data.get("sim-status", {}).get("children") == "Status: Lesson complete":
                completion_delayed.set()
                overlapping_tick.wait(timeout=5)
        return response

    page, url, errors = browser_page
    page.set_viewport_size({"width": width, "height": 900})
    page.goto(url, wait_until="networkidle")
    page.locator("#academy-level-1-button").click()
    page.locator("#lesson-intro-dismiss-button").click()
    page.locator("#sim-speed-slider [role=slider]").press("End")
    page.locator("#start-button").click()
    next_lesson = page.get_by_role("button", name="Next: Lesson 2 Basic Ordering and PNA")
    expect(next_lesson).to_be_visible(timeout=45000)
    next_lesson.click(timeout=5000)
    expect(page.locator("#lesson-title")).to_have_text("Basic Ordering and PNA")
    assert overlapping_tick.is_set()
    assert errors == []


@pytest.mark.parametrize("width", [390, 1440])
def test_academy_shortcut_and_simulator_review_states(browser_page, width):
    from playwright.sync_api import expect

    page, url, errors = browser_page
    page.set_viewport_size({"width": width, "height": 900})
    page.goto(url, wait_until="networkidle")
    page.locator("#academy-up-next").click()
    expect(page.locator("#lesson-title")).to_have_text("On Hand and Usage")
    page.locator("#lesson-intro-dismiss-button").click()
    page.locator("#return-to-menu-button").click()
    _unlock_academy(page)
    page.locator("#academy-simulator-button").click()
    if width == 390:
        _switch_to_dark_grid(page)
    # Dash can replace the metric headings during a refresh. Measure the current nodes together.
    heading_sizes = page.wait_for_function(
        """() => {
            const headings = document.querySelectorAll('.simulator-metrics .metric-label');
            if (headings.length !== 5) return false;
            return Array.from(headings, heading => parseFloat(getComputedStyle(heading).fontSize));
        }""",
        timeout=5000,
    ).json_value()
    assert min(heading_sizes) >= 18, heading_sizes
    policy = page.locator("details").filter(has=page.get_by_text("Global Parameters", exact=True))
    assert not policy.evaluate("node => node.open")
    expect(page.locator("#apply-asq-button")).not_to_be_visible()
    policy.locator("summary").click()
    expect(page.locator("#update-params-button")).to_be_visible()
    page.locator("#asq-controls-shell summary").press("Enter")
    expect(page.locator("#apply-asq-button")).to_be_visible()
    expect(page.locator(".fill-all small")).to_contain_text("Target: 95%")
    expect(page.locator(".fill-all strong")).to_have_text("—")
    page.get_by_text("Last 30 days", exact=True).click()
    expect(page.locator(".fill-rolling .fill-gauge")).to_be_visible()

    page.locator("#add-item-button").click()
    with page.expect_download() as downloaded:
        page.get_by_role("link", name="Download sample CSV").click()
    assert downloaded.value.suggested_filename == "sample-items.csv"
    assert (
        downloaded.value.path().read_text().startswith("Monthly Usage,Lead Time (Days),Item Cost")
    )
    page.locator("#add-item-modal .btn-close").click()
    page.locator("#po-overview-button").click()
    cancel = page.locator("#po-cancel-button")
    expedite = page.locator("#po-expedite-button")
    expect(cancel).to_be_disabled()
    expect(expedite).to_be_disabled()
    grid = page.locator("#po-overview-grid")
    selection = grid.locator(".ag-header-select-all input")
    empty_orders = grid.locator(".ag-overlay-no-rows-center").filter(
        has_text="No open purchase orders"
    )
    expect(empty_orders).to_be_visible()
    page.locator("#po-overview-close").click()
    page.locator("#place-custom-order-button").click()
    first_cell = page.locator("#custom-order-grid [role=gridcell]").first
    first_cell.click()
    first_cell.press("Control+ArrowRight")
    cell = page.locator("#custom-order-grid .custom-order-qty-cell").first
    cell.click()
    editor = cell.locator("input")
    editor.fill("12")
    editor.press("Enter")
    page.locator("#place-order-button").click()
    page.locator("#po-overview-button").click()
    expect(selection).to_be_enabled()
    selection.check()
    expect(cancel).to_be_enabled()
    expect(expedite).to_be_enabled()
    cancel.click()
    expect(empty_orders).to_be_visible()
    expect(cancel).to_be_disabled()
    assert errors == []
