from __future__ import annotations

from imsim.services.training import build_level_state, is_action_allowed

SESSION_ID = "rc-override-session"


def _post_override(dash_app, client, value):
    output = next(
        key for key in dash_app.callback_map if "review-cycle-override-feedback.children" in key
    )
    session_output = output.split("...")[0].removeprefix("..")
    return client.post(
        "/_dash-update-component",
        json={
            "output": output,
            "outputs": [
                {"id": "session-revision", "property": session_output.split(".", 1)[1]},
                {"id": "review-cycle-override-feedback", "property": "children"},
            ],
            "inputs": [{"id": "review-cycle-override-input", "property": "value", "value": value}],
            "changedPropIds": ["review-cycle-override-input.value"],
            "state": [
                {"id": "user-data-store", "property": "data", "value": {"uuid": SESSION_ID}},
                {"id": "session-revision", "property": "data", "value": None},
            ],
        },
    )


def test_synced_review_cycle_value_does_not_flash_a_locked_warning(dash_app, client):
    """Opening a view writes the session's review cycle into the RC Override input.

    That programmatic change used to reach the override handler, which flashed
    "Review Cycle Override unlocks in later lessons." on lessons where it's locked,
    and briefly in the simulator when the handler still saw the previous view.
    """
    state = build_level_state("level-1")
    assert not is_action_allowed(state, "review_cycle_override")
    dash_app.server.extensions["imsim_repository"].save(SESSION_ID, state)
    review_cycle = state.global_settings.review_cycle_days

    synced = _post_override(dash_app, client, review_cycle)
    assert synced.status_code == 204, synced.get_data(as_text=True)

    edited = _post_override(dash_app, client, review_cycle + 5)
    assert edited.status_code == 200
    assert "unlocks in later lessons" in edited.get_data(as_text=True)
