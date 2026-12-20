"""Taiwan wall-clock research schedule. Updates belong to guard.state_edit()."""
from datetime import datetime, timedelta
import patrol_guard as guard

HOURS = (0, 4, 8, 12, 16, 20)
RECEIPTS = {"NO_NEW_RESEARCH", "RESEARCH_LIST_VERIFIED", "REWARD_CONFIRMED"}
MIN_RETRY = timedelta(seconds=120)
MAX_ATTEMPTS = 3


def taipei(value):
    dt = datetime.fromisoformat(value) if isinstance(value, str) else value
    if dt.utcoffset() is None:
        raise ValueError("社群排程時間缺少時區")
    return dt.astimezone(guard.TZ)


def slot(value):
    dt = taipei(value)
    return dt.replace(hour=dt.hour // 4 * 4, minute=0, second=0, microsecond=0).isoformat()


def next_slot(value):
    return (taipei(slot(value)) + timedelta(hours=4)).isoformat()


def due(state, now):
    """A receipt always takes priority over a new visit, even across midnight."""
    current = slot(now)
    if state.get("receipt") or (state.get("last_success_slot") or "") >= current:
        return None
    return current


def tick(account, now):
    state = account.setdefault("social_schedule", {})
    current = due(state, now)
    state["pending_slot"] = current
    return state


def ready(state, now):
    current = due(state, now)
    if not current:
        return False
    if state.get("last_attempt_slot") != current:
        return True
    return (state.get("attempts", 0) < MAX_ATTEMPTS and
            taipei(now) >= taipei(state["last_attempt_at"]) + MIN_RETRY)


def begin(account, now):
    state = tick(account, now)
    if not ready(state, now):
        raise ValueError("社群尚未到期、已有領取結果或重試受限")
    current = state["pending_slot"]
    count = state.get("attempts", 0) if state.get("last_attempt_slot") == current else 0
    state.update(last_attempt_slot=current, last_attempt_at=taipei(now).isoformat(),
                 attempts=count + 1, result="IN_PROGRESS")
    return current


def received(account, receipt):
    if receipt["result"] not in RECEIPTS or not receipt.get("evidence"):
        raise ValueError("缺少社群領取或檢查證據")
    state = account["social_schedule"]
    state.update(receipt=receipt, pending_slot=None, result="RETURN_PENDING")


def fail(account, now, reason, evidence):
    state = account["social_schedule"]
    state.update(result="RETURN_PENDING" if state.get("receipt") else "FAILED",
                 failure={"at": now, "reason": str(reason), "evidence": evidence})


def complete(account, now, camp_evidence):
    """Only after two camp frames and the camera interlock have succeeded."""
    state = account["social_schedule"]
    receipt = state["receipt"]
    if not camp_evidence or not receipt.get("evidence") or receipt["result"] not in RECEIPTS:
        raise ValueError("社群結果或回營證據不完整")
    stamp = taipei(now).isoformat(timespec="milliseconds")
    state.update(last_success_slot=state["last_attempt_slot"], last_success_at=stamp,
                 last_receipt=receipt, camp_evidence=camp_evidence, result=receipt["result"],
                 next_slot=next_slot(state["last_attempt_slot"]))
    del state["receipt"]
    account["last_social_success_at"] = stamp
    return tick(account, now)


def record_verified_visit(attempt_at, result, evidence, camp_evidence, completed_at=None, receipt_at=None):
    """Record a supervised calibration visit using the same transaction as the engine."""
    completed_at = completed_at or guard.now()
    receipt_at = receipt_at or completed_at
    if not taipei(attempt_at) <= taipei(receipt_at) <= taipei(completed_at):
        raise ValueError("社群實測時間順序不符")
    with guard.state_edit() as data:
        account = data["accounts"][guard.ACCOUNT]
        begin(account, attempt_at)
        account["last_social_opened_at"] = attempt_at
        received(account, {"at": receipt_at, "result": result, "evidence": evidence})
        return complete(account, completed_at, camp_evidence)
