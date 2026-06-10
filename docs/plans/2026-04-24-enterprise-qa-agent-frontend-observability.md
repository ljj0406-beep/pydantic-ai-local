# Enterprise QA Agent Frontend Observability Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Upgrade the FastAPI frontend so users can inspect retrieval quality, recall/coverage, evidence, and evaluation summaries directly in the browser.

**Architecture:** Keep the agent and retriever as the source of truth. Add a thin observability layer that exposes structured query metrics and golden-case evaluation summaries through JSON endpoints, then render them in the existing server-rendered UI with lightweight HTML/CSS/vanilla JS. Avoid a heavy frontend framework; keep the page fast, testable, and easy to extend.

**Tech Stack:** Python 3.11+, FastAPI, Pydantic, vanilla JavaScript/CSS, pytest, existing `enterprise_qa_agent` retrieval and evaluation modules.

### Task 1: Add structured retrieval metrics to query responses

**Files:**
- Modify: `enterprise_qa_agent/web.py`
- Modify: `enterprise_qa_agent/agent.py`
- Test: `tests/enterprise_qa_agent/test_web.py`

**Step 1: Write the failing test**

```python
def test_query_endpoint_includes_retrieval_metrics(monkeypatch):
    response = client.post("/api/query", json={"repo": repo, "question": question, "top_k": 3})
    payload = response.json()
    assert payload["evidence"]["metrics"]["hit_count"] == 3
    assert payload["evidence"]["metrics"]["unique_paths"] >= 1
```

**Step 2: Run test to verify it fails**

Run: `.\.venv\Scripts\python.exe -m pytest tests\enterprise_qa_agent\test_web.py -v`
Expected: FAIL because `metrics` does not exist yet.

**Step 3: Write minimal implementation**

Add a small `QueryMetrics`/`EvidenceMetrics` model to the web response, and populate it from the current `RAGContext` plus top hits. Keep the numbers simple and deterministic:
- `hit_count`
- `unique_paths`
- `code_hit_ratio`
- `citation_count`
- `selected_top_k`

**Step 4: Run test to verify it passes**

Run: `.\.venv\Scripts\python.exe -m pytest tests\enterprise_qa_agent\test_web.py -v`
Expected: PASS.

**Step 5: Commit**

```bash
git add enterprise_qa_agent/agent.py enterprise_qa_agent/web.py tests/enterprise_qa_agent/test_web.py
git commit -m "feat: add retrieval metrics to web responses"
```

### Task 2: Add a recall drawer and evidence explorer to the page

**Files:**
- Modify: `enterprise_qa_agent/web.py`
- Test: `tests/enterprise_qa_agent/test_web.py`

**Step 1: Write the failing test**

```python
def test_homepage_exposes_recall_and_evidence_controls():
    text = client.get("/").text
    assert "查看召回率" in text
    assert "Evidence" in text
    assert "Top evidence" in text
```

**Step 2: Run test to verify it fails**

Run: `.\.venv\Scripts\python.exe -m pytest tests\enterprise_qa_agent\test_web.py -v`
Expected: FAIL because the controls are not present yet.

**Step 3: Write minimal implementation**

Add a right-side drawer or expandable panel that shows:
- retrieval metrics
- top retrieved chunks
- file/path badges
- a compact “召回率 / 覆盖率” summary

Keep it server-rendered with a small amount of JavaScript to toggle visibility and re-render the evidence state after each query.

**Step 4: Run test to verify it passes**

Run: `.\.venv\Scripts\python.exe -m pytest tests\enterprise_qa_agent\test_web.py -v`
Expected: PASS.

**Step 5: Commit**

```bash
git add enterprise_qa_agent/web.py tests/enterprise_qa_agent/test_web.py
git commit -m "feat: add recall drawer to web ui"
```

### Task 3: Expose golden-case evaluation summary in the UI

**Files:**
- Modify: `enterprise_qa_agent/evals/__init__.py`
- Modify: `enterprise_qa_agent/web.py`
- Test: `tests/enterprise_qa_agent/test_golden_cases.py`

**Step 1: Write the failing test**

```python
def test_eval_summary_endpoint_returns_pass_rate(monkeypatch):
    response = client.get("/api/evals/summary")
    payload = response.json()
    assert "pass_rate" in payload
    assert "failed_cases" in payload
```

**Step 2: Run test to verify it fails**

Run: `.\.venv\Scripts\python.exe -m pytest tests\enterprise_qa_agent\test_golden_cases.py -v`
Expected: FAIL because the endpoint does not exist yet.

**Step 3: Write minimal implementation**

Add a summary endpoint that wraps `run_golden_evaluation(...)` and returns:
- `total_cases`
- `passed_cases`
- `failed_cases`
- `pass_rate`
- `top_failed_cases`
- `cases_source`

Wire the “查看召回率” button to fetch this summary and render it in the drawer.

**Step 4: Run test to verify it passes**

Run: `.\.venv\Scripts\python.exe -m pytest tests\enterprise_qa_agent\test_golden_cases.py -v`
Expected: PASS.

**Step 5: Commit**

```bash
git add enterprise_qa_agent/evals/__init__.py enterprise_qa_agent/web.py tests/enterprise_qa_agent/test_golden_cases.py
git commit -m "feat: expose golden evaluation summary"
```

### Task 4: Polish accessibility, empty states, and responsive layout

**Files:**
- Modify: `enterprise_qa_agent/web.py`
- Test: `tests/enterprise_qa_agent/test_ui_observability.py`

**Step 1: Write the failing test**

```python
def test_ui_has_accessible_loading_and_empty_states():
    text = client.get("/").text
    assert "aria-live" in text
    assert "No evidence yet" in text
    assert "loading" in text.lower()
```

**Step 2: Run test to verify it fails**

Run: `.\.venv\Scripts\python.exe -m pytest tests\enterprise_qa_agent\test_ui_observability.py -v`
Expected: FAIL.

**Step 3: Write minimal implementation**

Add:
- loading status text while query/eval requests are in flight
- an empty-state panel before the first query
- responsive layout tweaks for narrow screens
- simple accessibility attributes for the result and evidence areas

**Step 4: Run test to verify it passes**

Run: `.\.venv\Scripts\python.exe -m pytest tests\enterprise_qa_agent\test_ui_observability.py -v`
Expected: PASS.

**Step 5: Commit**

```bash
git add enterprise_qa_agent/web.py tests/enterprise_qa_agent/test_ui_observability.py
git commit -m "feat: polish frontend observability ui"
```
