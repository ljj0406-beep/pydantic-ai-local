# Follow-up Question Session Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Add multi-turn follow-up Q&A with a per-session 10-question limit and keep the existing traceability.

**Architecture:** Store lightweight session state in the runtime, keyed by `session_id`/`context_id`. Each new question reuses the same session context, appends the latest turn to the session history, and trims or rejects requests once the window reaches 10 questions. The UI will persist the active session ID so the user can keep asking without resetting the conversation.

**Tech Stack:** FastAPI, Pydantic, in-memory runtime state, existing task store, vanilla browser JS.

### Task 1: Add session state and limit enforcement

**Files:**
- Create: `multi_agent_framework/session.py`
- Modify: `multi_agent_framework/runtime.py`
- Modify: `multi_agent_framework/web.py`
- Test: `tests/multi_agent_framework/test_web.py`

**Step 1: Write the failing test**

Add a test that submits two questions with the same `context_id` and asserts the second prompt includes the earlier turn, and a test that the 11th question in one session is rejected.

**Step 2: Run test to verify it fails**

Run: `PYTHONPATH=e:\open-source\pydantic-ai-local .\.venv\Scripts\python.exe -m pytest tests\multi_agent_framework\test_web.py -k session`
Expected: fail because session state does not exist yet.

**Step 3: Write minimal implementation**

Implement a small `ConversationSessionStore` with:
- `resolve_session_id(...)`
- `build_prompt_context(...)`
- `record_turn(...)`
- `question_count` enforcement at 10

**Step 4: Run test to verify it passes**

Run the same pytest command.

**Step 5: Commit**

No commit required.

### Task 2: Expose session ID in API and UI

**Files:**
- Modify: `multi_agent_framework/web.py`

**Step 1: Write the failing test**

Add assertions that task responses include `session_id` and that JSON-RPC message/send also returns it.

**Step 2: Run test to verify it fails**

Run: `PYTHONPATH=e:\open-source\pydantic-ai-local .\.venv\Scripts\python.exe -m pytest tests\multi_agent_framework\test_a2a_compat.py tests\multi_agent_framework\test_web.py`

**Step 3: Write minimal implementation**

Thread `session_id` through REST and JSON-RPC payloads, and keep `context_id` as the compatibility alias.

**Step 4: Run test to verify it passes**

Run the same pytest command.

**Step 5: Commit**

No commit required.

### Task 3: Keep the console usable for repeated follow-up questions

**Files:**
- Modify: `multi_agent_framework/web.py`

**Step 1: Write the failing test**

Add a homepage test that checks the page exposes the active session state controls and a reset action.

**Step 2: Run test to verify it fails**

Run: `PYTHONPATH=e:\open-source\pydantic-ai-local .\.venv\Scripts\python.exe -m pytest tests\multi_agent_framework\test_web.py -k homepage`

**Step 3: Write minimal implementation**

Add a persistent session ID in browser storage, a reset control, and render the current session ID and remaining question count.

**Step 4: Run test to verify it passes**

Run the same pytest command.

**Step 5: Commit**

No commit required.
