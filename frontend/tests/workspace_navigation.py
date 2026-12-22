"""Run with Python Playwright and the URL of a local Quarry server using a disposable workspace."""
import re
import sys
from urllib.parse import urlsplit

from playwright.sync_api import expect, sync_playwright


def exercise_turn_status(browser, origin, width):
    page = browser.new_page(viewport={"width": width, "height": 850}, reduced_motion="reduce")
    errors = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.goto(origin + "/workspace?sample=1")
    expect(page.get_by_role("button", name="Ask Argus AI", exact=True)).to_be_visible(timeout=25000)
    prompt = page.locator("#workspace-prompt")
    prompt.fill("Show total quantity by customer city.")
    prompt.press("Enter")
    comparison = page.get_by_role("article", name="Quarry message").last
    expect(comparison.get_by_text("Result preview (5 rows)")).to_be_visible(timeout=25000)
    prompt.fill("Which one did best?")
    prompt.press("Enter")
    pause = page.get_by_role("region", name="Waiting for your answer")
    expect(pause).to_be_visible()
    expect(pause.get_by_label("Your answer")).to_be_focused()
    expect(pause).to_contain_text("measure")
    progress = page.locator(".aurora-thinking-card")
    expect(progress).to_have_count(0)
    reply = "Highest total quantity. Break ties by city ascending. Just city and total quantity, please."
    pause.get_by_label("Your answer").fill(reply)
    with page.expect_request(lambda request: urlsplit(request.url).path == "/api/session/turns") as sent:
        pause.get_by_role("button", name="Send answer").click()
    assert sent.value.post_data_json["text"] == reply and sent.value.post_data_json["interrupt_id"]
    expect(pause).to_have_count(0)
    winner = page.get_by_role("article", name="Quarry message").last
    expect(winner.get_by_text("Result preview (1 row)")).to_be_visible(timeout=25000)
    row = winner.locator(".dock-inline-result")
    expect(row.get_by_text("Austin", exact=True)).to_be_visible()
    expect(row.get_by_text("12", exact=True)).to_be_visible()
    first_grid = page.get_by_role("article", name="Quarry message").filter(has_text=re.compile(r'(?:Result preview|Full result) \(5 rows\)'))
    expect(first_grid).to_have_count(1)
    first_grid.get_by_role('button', name='Full view').click()
    expect(first_grid.get_by_role('button', name='Close full view')).to_be_visible()
    expect(first_grid.locator('.dock-inline-result')).to_contain_text('Austin')
    first_grid.get_by_role('button', name='Close full view').click()
    expect(progress).to_have_count(0)
    expect(prompt).to_be_enabled()

    prompt.fill("Which one did best?")
    prompt.press("Enter")
    expect(pause).to_be_visible()
    expect(first_grid.get_by_role('button', name='Full view')).to_be_visible()
    page.reload()
    expect(pause).to_be_visible()
    expect(first_grid.get_by_role('button', name='Full view')).to_be_visible()
    pause.get_by_role("button", name="Cancel request").click()
    expect(page.get_by_text("Cancelled", exact=True).last).to_be_visible()
    expect(pause).to_have_count(0)

    page.reload()
    page.get_by_role("button", name=re.compile(r"^Chat \(\d+\)$")).click()
    expect(first_grid.get_by_role('button', name='Full view')).to_be_visible()

    # Control the wire replies to exercise a stuck stage, a dropped poll, and delayed cancel settlement.
    state = {"fail_poll": False, "finish": False, "cancel_count": 0}

    def start(route):
        snapshot = route.fetch().json()
        state["snapshot"] = snapshot
        route.fulfill(json=snapshot)

    def activity(route):
        if state["fail_poll"]:
            state["fail_poll"] = False
            route.abort()
        elif state["finish"]:
            stopped = {"role": "assistant", "text": "Stopped the rehearsal query.", "status": "cancelled",
                       "execution_status": "cancelled", "stop_reason": "cancelled"}
            session = {**state["snapshot"], "busy": False, "active_stage": None, "stop_reason": "cancelled",
                       "messages": [*state["snapshot"]["messages"], stopped]}
            route.fulfill(json={"busy": False, "session": session})
        else:
            route.fulfill(json={"busy": True, "active_stage": "Drafting SQL", "activity": ["Planning the steps (0.3s)"],
                                "timings": {"elapsed_ms": 4300}, "counters": {}})

    def cancel(route):
        state["cancel_count"] += 1
        route.fulfill(json={**state["snapshot"], "busy": True, "stop_reason": "cancelled"})

    page.route("**/api/session/turns", start)
    page.route("**/api/session/activity?*", activity)
    page.route("**/api/session/cancel", cancel)
    prompt.fill("Show tables")
    prompt.press("Enter")
    expect(progress).to_contain_text("Drafting SQL")
    expect(progress).to_contain_text("4s")
    box = progress.bounding_box()
    assert box and 0 <= box["x"] and box["x"] + box["width"] <= width + 1
    state["fail_poll"] = True
    expect(progress).to_contain_text("Reconnecting to Quarry")
    expect(progress).to_contain_text("Drafting SQL")
    stop = progress.get_by_role("button", name="Cancel active turn")
    stop.click()
    expect(progress).to_contain_text("Stopping request")
    expect(stop).to_be_disabled()
    state["finish"] = True
    expect(progress).to_have_count(0)
    expect(prompt).to_be_enabled()
    expect(page.get_by_text("Stopped the rehearsal query.")).to_be_visible()
    assert state["cancel_count"] == 1 and not errors, errors
    page.close()
    print(f"PASS clarification reply and result, stalled stage, reconnection and cancel settlement at {width}px", flush=True)


def exercise(browser, origin):
    context = browser.new_context(viewport={"width": 1440, "height": 900}, reduced_motion="reduce")
    page = context.new_page()
    page.set_default_timeout(5000)
    errors = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    with page.expect_response(lambda response: response.url == origin + "/api/session"
                              and response.request.method == "POST") as opened:
        page.goto(origin + "/?intro=0")
        page.get_by_role("link", name="Open workspace", exact=True).first.click()
    created = opened.value
    assert created.ok
    original_id = created.json()["id"]
    original_title = f"Navigation draft {original_id[:8]}"
    named = page.request.patch(
        f"{origin}/api/sessions/{original_id}", data={"title": original_title},
        headers={"X-Workspace-Owner": created.request.headers["x-workspace-owner"]},
    )
    assert named.ok
    prompt = page.locator("#workspace-prompt")
    expect(prompt).to_be_enabled()
    depth = page.evaluate("history.length")
    prompt.fill("hello")
    prompt.press("Backspace")
    expect(prompt).to_have_value("hell")
    page.locator("#main").focus()
    page.evaluate("""window.addEventListener('keydown', e => window.backspacePrevented = e.defaultPrevented, {once:true})""")
    page.keyboard.press("Backspace")
    assert page.evaluate("window.backspacePrevented")
    assert urlsplit(page.url).path == "/workspace"
    print("PASS Backspace edits text and stays in the workspace outside an editor", flush=True)

    sessions = page.get_by_title("Switch or create chat sessions")
    sessions.click()
    history_dialog = page.get_by_role("dialog", name="Chat sessions history")
    expect(history_dialog).to_be_visible()
    expect(history_dialog.locator(".session-item.is-active")).to_be_visible()
    original_count = history_dialog.locator(".session-item").count()
    page.evaluate("history.back()")
    expect(history_dialog).to_have_count(0)
    expect(sessions).to_be_focused()
    leave = page.get_by_role("dialog", name="Leave workspace?")
    for _ in range(2):
        page.evaluate("history.back()")
        expect(leave).to_be_visible()
        expect(leave.get_by_role("button", name="Stay in workspace")).to_be_focused()
        page.keyboard.press("Escape")
        expect(leave).to_have_count(0)
    assert page.evaluate("history.length") == depth
    expect(prompt).to_have_value("hell")
    print("PASS Back closes one layer, Escape restores focus, history length stays fixed", flush=True)

    sessions.click()
    history_dialog.get_by_role("button", name="New", exact=True).click()
    expect(prompt).to_have_value("")
    prompt.fill("second chat draft")
    page.get_by_role("link", name="Quarry DB home").click()
    leave.get_by_role("button", name="Leave workspace", exact=True).click()
    page.wait_for_url(origin + "/?intro=0")
    page.evaluate("history.forward()")
    expect(prompt).to_have_value("second chat draft")
    page.reload()
    expect(prompt).to_have_value("second chat draft")
    expect(prompt).to_be_enabled()
    sessions.click()
    expect(history_dialog.locator(".session-item")).to_have_count(original_count + 1)
    history_dialog.locator(".session-select-btn").filter(has=page.get_by_text(original_title, exact=True)).click()
    expect(prompt).to_have_value("hell")
    print("PASS explicit Leave, Forward, reload and switching chats restore the correct draft", flush=True)

    page.goto(origin + "/workspace?sample=1")
    argus = page.get_by_role("button", name="Ask Argus AI", exact=True)
    expect(argus).to_be_visible(timeout=25000)
    argus.click()
    prompt.fill("How many rows are in this result?")
    with page.expect_response(lambda r: r.url.endswith("/api/argus/ask") and r.request.method == "POST") as response:
        prompt.press("Enter")
    assert response.value.ok
    expect(prompt).to_have_value("", timeout=10000)
    print("PASS sample result opens Argus and the composer uses the analysis API", flush=True)

    page.get_by_role("button", name="Results & SQL", exact=True).click()
    requests = []
    page.on("request", lambda request: requests.append(urlsplit(request.url).path))
    prompt.fill("How many orders are there?")
    prompt.press("Enter")
    expect(page.get_by_text("total: 12.", exact=False).first).to_be_visible()
    assert "/api/session/activity" in requests
    assert "/api/session" not in requests and "/api/explorer/catalog" not in requests, requests
    print("PASS query completion renders without a second snapshot or catalog request", flush=True)

    page.get_by_role("button", name="Import", exact=True).click()
    upload = page.get_by_role("dialog")
    content = "item,quantity\n" + "".join(f"item_{i:02},{i}\n" for i in range(1, 86))
    upload.locator('input[type="file"]').set_input_files({
        "name": "preview_items.csv", "mimeType": "text/csv", "buffer": content.encode(),
    })
    upload.get_by_role("button", name="Import data", exact=True).click()
    expect(upload).to_have_count(0)
    page.keyboard.press("Escape")
    page.get_by_role("button", name="Data", exact=True).click()
    panel = page.locator(".data-panel-card")
    expect(panel.locator("tbody tr")).to_have_count(40)
    expect(panel.locator(".mobile-row-card")).to_have_count(0)
    panel.get_by_role("button", name="Next rows").click()
    expect(panel.locator("tbody tr").first).to_contain_text("item_41")
    panel.get_by_role("button", name="Next rows").click()
    expect(panel.locator("tbody tr")).to_have_count(5)
    expect(panel.get_by_role("button", name="Next rows")).to_be_disabled()
    page.set_viewport_size({"width": 375, "height": 850})
    expect(panel.locator("table")).to_have_count(0)
    expect(panel.locator(".mobile-row-card")).to_have_count(20)
    previous = panel.get_by_role("button", name="Previous rows")
    previous.evaluate("button => button.scrollIntoView({block: 'center'})")
    previous.click()
    expect(panel.locator(".mobile-row-card").first).to_contain_text("item_21")
    print("PASS desktop and mobile previews render only the requested page", flush=True)

    for width in (375, 768, 1440):
        direct = browser.new_page(viewport={"width": width, "height": 850}, reduced_motion="reduce")
        direct.goto(origin + "/workspace")
        expect(direct.locator("#workspace-prompt")).to_be_enabled()
        direct.locator("#workspace-prompt").click()
        direct.evaluate("history.back()")
        dialog = direct.get_by_role("dialog", name="Leave workspace?")
        expect(dialog).to_be_visible()
        box = dialog.bounding_box()
        assert box and 0 <= box["x"] and box["x"] + box["width"] <= width + 1
        dialog.get_by_role("button", name="Leave workspace", exact=True).click()
        direct.wait_for_url(origin + "/")
        direct.close()
    assert not errors, errors
    print("PASS direct entry and leave at 375, 768 and 1440 px; no uncaught JavaScript errors", flush=True)
    context.close()
    for width in (375, 1440):
        exercise_turn_status(browser, origin, width)


if __name__ == "__main__":
    with sync_playwright() as playwright:
        with playwright.chromium.launch() as browser:
            exercise(browser, sys.argv[1].rstrip("/"))
