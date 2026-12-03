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
    from playwright.sync_api import expect

    grid = page.locator("#inventory-table-grid")
    grid.scroll_into_view_if_needed()
    expect(grid).to_have_css("opacity", "1")
    grid.locator(".ag-center-cols-container .ag-row").first.wait_for(state="visible")
    sizes = grid.evaluate(
        """grid => ({
            rowHeight: grid.querySelector('.ag-center-cols-container .ag-row')
                .getBoundingClientRect().height,
            headerHeight: grid.querySelector('.ag-header').getBoundingClientRect().height
        })"""
    )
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

    page.locator("#theme-toggle").click()
    expect(page.locator("#inventory-table-grid")).to_have_class(re.compile("ag-theme-quartz-dark"))
    _assert_grid_readable(page)

    page.get_by_text("Last 30 days", exact=True).click()
    initial_day = page.locator("#day-display").inner_text()
    page.locator("#start-button").click()
    expect(page.locator("#day-display")).not_to_have_text(initial_day, timeout=10000)
    page.locator("#start-button").click()
    expect(page.locator("#start-button")).to_have_text("Resume simulation")
    expect(page.locator(".fill-rolling")).to_be_visible()

    page.locator("#simulator-return-button").click()
    expect(page.locator("#academy-menu-shell")).to_be_visible()
    page.locator("#academy-level-2-button").click()
    page.locator("#lesson-intro-dismiss-button").click()
    _assert_grid_readable(page)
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
    from playwright.sync_api import expect

    page.locator("#theme-toggle").click()
    expect(page.locator("#inventory-table-grid")).to_have_class(re.compile("ag-theme-quartz-dark"))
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


@pytest.mark.parametrize("width", [390, 570, 590, 820, 1100, 1199])
def test_lessons_use_available_width_and_keep_snapshot_below_inventory(browser_page, width):
    from playwright.sync_api import expect

    page, url, errors = browser_page
    page.set_viewport_size({"width": width, "height": 900})
    page.goto(url, wait_until="networkidle")
    _unlock_academy(page)
    for level in range(1, 20):
        page.locator(f"#academy-level-{level}-button").click()
        page.locator("#lesson-intro-dismiss-button").click()
        expect(page.locator("#dashboard-shell")).to_have_class(
            re.compile(rf"\blesson-level-{level}\b")
        )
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
        if "inventory-panel" in cards:
            assert cards["service-panel"]["y"] - cards["inventory-panel"]["bottom"] >= 8, context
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


@pytest.mark.parametrize("width", [576, 820])
def test_expanded_lesson_snapshot_headers_fit(browser_page, width):
    from playwright.sync_api import expect

    page, url, errors = browser_page
    page.set_viewport_size({"width": width, "height": 900})
    page.goto(url, wait_until="networkidle")
    _unlock_academy(page)
    page.locator("#academy-level-14-button").click()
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
def test_simulator_service_values_stay_inside_card(browser_page, width):
    page, url, errors = browser_page
    page.set_viewport_size({"width": width, "height": 900})
    page.goto(url, wait_until="networkidle")
    _unlock_academy(page)
    page.locator("#academy-simulator-button").click()
    # Dash may replace service-card children after the simulator becomes visible.
    # Query and measure the current nodes in one browser turn, without a stale handle.
    bounds = page.wait_for_function(
        """() => {
            const card = document.querySelector('#service-panel > .card');
            const values = [...(card?.querySelectorAll('.metric-row dd') ?? [])];
            if (!values.length || !values[0].checkVisibility()) return false;
            return {
                card: card.getBoundingClientRect().toJSON(),
                right: Math.max(...values.map(v => v.getBoundingClientRect().right)),
                overflow: Math.max(...values.map(v => v.scrollWidth - v.clientWidth))
            };
        }"""
    ).json_value()
    assert bounds["right"] <= bounds["card"]["right"], bounds
    assert bounds["overflow"] <= 1, bounds
    assert errors == []


@pytest.mark.parametrize("width", [390, 820])
def test_stacked_simulator_leads_with_run_controls_and_chart(browser_page, width):
    page, url, errors = browser_page
    page.set_viewport_size({"width": width, "height": 900})
    page.goto(url, wait_until="networkidle")
    _unlock_academy(page)
    page.locator("#academy-simulator-button").click()
    order = page.wait_for_function(
        """() => {
            const ids = ['session-panel', 'graph-panel', 'kpi-strip', 'actions-panel',
                'service-panel', 'inventory-panel'];
            const tops = ids.map(id => document.getElementById(id)?.getBoundingClientRect());
            if (tops.some(r => !r || !r.height)) return false;
            return ids.map((id, i) => [id, Math.round(tops[i].top)]);
        }"""
    ).json_value()
    tops = [top for _, top in order]
    assert tops == sorted(tops), order
    assert errors == []


def test_phone_academy_rows_stay_compact(browser_page):
    page, url, errors = browser_page
    page.set_viewport_size({"width": 390, "height": 844})
    page.goto(url, wait_until="networkidle")
    rows = _measure_all(
        page,
        "#academy-menu-shell .academy-lesson-row",
        """rows => rows.map(row => ({
            next: !!row.querySelector('.academy-lesson-state.is-next'),
            height: Math.round(row.getBoundingClientRect().height),
            start: (() => {
                const button = row.querySelector('.imsim-button');
                return button && button.getClientRects().length
                    ? Math.round(button.getBoundingClientRect().width) : 0;
            })(),
            width: Math.round(row.getBoundingClientRect().width),
        }))""",
    )
    upcoming = [row for row in rows if row["next"]]
    later = [row for row in rows if not row["next"]]
    assert len(upcoming) == 1
    # The next lesson keeps its Start across the row; locked lessons are one line.
    assert upcoming[0]["start"] > upcoming[0]["width"] / 2, upcoming
    assert all(row["start"] == 0 and row["height"] <= 72 for row in later), later
    assert errors == []


def test_simulator_inventory_grid_fits_its_rows(browser_page):
    page, url, errors = browser_page
    page.set_viewport_size({"width": 1440, "height": 900})
    page.goto(url, wait_until="networkidle")
    _unlock_academy(page)
    page.locator("#academy-simulator-button").click()
    gap = page.wait_for_function(
        """() => {
            const grid = document.getElementById('inventory-table-grid');
            const rows = [...(grid?.querySelectorAll('.ag-center-cols-container .ag-row') ?? [])];
            if (!rows.length) return false;
            const body = grid.querySelector('.ag-body-viewport').getBoundingClientRect();
            const last = Math.max(...rows.map(r => r.getBoundingClientRect().bottom));
            return {rows: rows.length, empty: Math.round(body.bottom - last)};
        }"""
    ).json_value()
    assert 0 <= gap["empty"] <= 2, gap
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
            // Compact phone rows hide the formula and Start of lessons that aren't next.
            if (!e.getClientRects().length) return false;
            const bounds = e.getBoundingClientRect();
            const parent = e.parentElement.getBoundingClientRect();
            return bounds.right > parent.right + 1 || bounds.left < parent.left - 1;
        }).map(e => e.textContent)""",
    )
    assert overflowing == []
    assert errors == []


@pytest.mark.parametrize("width", [320, 390, 575, 576, 820, 1440])
def test_lesson_intro_formulas_fit_the_tutorial_card(browser_page, width):
    from playwright.sync_api import expect

    page, url, errors = browser_page
    page.set_viewport_size({"width": width, "height": 844})
    page.goto(url, wait_until="networkidle")
    _unlock_academy(page)
    for level in range(1, 20):
        page.locator(f"#academy-level-{level}-button").click()
        modal = page.locator("#lesson-intro-modal")
        expect(modal, f"Lesson {level} at {width}px").to_be_visible()
        formulas = modal.locator(".lesson-formula-chip")
        expect(formulas.first).to_be_visible()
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

    @dash_app.server.after_request
    def delay_lesson_completion(response):
        if request.path != "/_dash-update-component":
            return response
        changes = (request.get_json(silent=True) or {}).get("changedPropIds", [])
        if "interval-component.n_intervals" not in changes:
            return response
        if completion_delayed.is_set():
            overlapping_tick.set()
        elif response.is_json:
            data = response.get_json().get("response", {})
            if data.get("sim-status", {}).get("children") == "Lesson complete":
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
        page.locator("#theme-toggle").click()
        expect(page.locator("#inventory-table-grid")).to_have_class(
            re.compile("ag-theme-quartz-dark")
        )
    # Dash can replace the metric headings during a refresh. Measure the current nodes together.
    # Labels stay quiet and legible; the figure under each label carries the emphasis.
    sizes = page.wait_for_function(
        """() => {
            const metrics = document.querySelectorAll('.simulator-metrics .metric-card');
            const labels = document.querySelectorAll('.simulator-metrics .metric-label');
            if (labels.length !== 5) return false;
            const size = el => el ? parseFloat(getComputedStyle(el).fontSize) : 0;
            return {
                labels: Array.from(labels, size),
                values: Array.from(metrics, card => size(card.querySelector('.metric-value')))
                    .filter(Boolean),
            };
        }""",
        timeout=5000,
    ).json_value()
    assert min(sizes["labels"]) >= 14, sizes
    assert sizes["values"] and min(sizes["values"]) > max(sizes["labels"]), sizes
    policy = page.locator("details").filter(has=page.get_by_text("Global parameters", exact=True))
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
    assert downloaded.value.path().read_text().startswith("Usage Rate,Lead Time,Item Cost")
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
