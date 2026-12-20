"""Exact active-run view under the shared state lock.

Only Engine._state and Engine._update use this view. Full state access, lifecycle
transitions and archiving retain their existing interfaces. Every read compares
the ENTIRE file under lock. Every update replaces a COMPLETE runtime document.
Accounts, sales, devices and sessions are always freshly decoded.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import json

import patrol_guard as guard

RUNS = b'"runs":{'


def _encode(value):
    return json.dumps(value,ensure_ascii=False,separators=(",",":")).encode("utf8")


@dataclass(frozen=True)
class Parts:
    run: str
    raw: bytes
    active: bytes
    start: int
    end: int

    def history(self):
        return memoryview(self.raw)[self.start:self.end]


def _split(raw, state, run):
    runs = state.get("runs")
    if (len(raw) < 256*1024 or not isinstance(runs,dict) or len(runs)<2
            or next(reversed(runs))!=run or not isinstance(run,str)
            or any(not isinstance(row,dict) or row.get("status") not in ("ABORTED","COMPLETED")
                   for key,row in runs.items() if key != run)):
        return None
    current = dict(state,runs={run:runs[run]})
    small = _encode(current)+b"\n"
    if small.count(RUNS)!=1:
        return None
    start = small.index(RUNS)+len(RUNS)
    prefix = _encode({key:row for key,row in runs.items() if key!=run})[1:-1]+b","
    end = start + len(prefix)
    # Accept only an exact round trip. This also rejects a nested, reordered,
    # noncanonical, duplicate-key or formatted input from the optimized path.
    if raw != b"".join((small[:start],prefix,small[start:])):
        return None
    return Parts(run,raw,small,start,end)


def _join(previous, state):
    if list(state["runs"]) != [previous.run]:
        raise guard.GuardError("巡場局部更新不可變更循環集合")
    small = _encode(state)+b"\n"
    # Ambiguous serialization is rebuilt from the complete locked version.
    if small.count(RUNS)!=1:
        return None
    i = small.index(RUNS)+len(RUNS)
    new = b"".join((small[:i],previous.history(),small[i:]))
    return Parts(previous.run,new,small,i,i+previous.end-previous.start)


class ActiveJournal:
    def __init__(self):
        self.parts = None
        self.hits = self.misses = 0

    def _load(self, run):
        raw = guard.STATE.read_bytes()
        prior = self.parts
        if prior is not None and prior.run == run and prior.raw == raw:
            self.hits += 1
            return json.loads(prior.active),prior
        self.misses += 1
        self.parts = None
        state = json.loads(raw.decode("utf-8-sig"))
        if not isinstance(state,dict) or state.get("schema_version")!=1:
            raise guard.GuardError("Unsupported runtime schema; refusing replacement")
        self.parts = p = _split(raw,state,run)
        if p is not None:
            state["runs"] = {run:state["runs"][run]}
        return state,p

    def read(self, run):
        with guard.file_lock(guard.LOCKS / "state.lock",wait=5):
            return self._load(run)[0]

    @contextmanager
    def edit(self, run):
        with guard.file_lock(guard.LOCKS / "state.lock",wait=5):
            state,p = self._load(run)
            revision = state["revision"]
            yield state
            state["revision"] = revision+1
            state["updated_at"] = guard.now()
            merged = _join(p,state) if p is not None else None
            if merged is None:
                if p is not None:
                    runs = json.loads(p.raw)["runs"]
                    runs[run] = state["runs"][run]
                    state["runs"] = runs
                guard.atomic_json(guard.STATE,state)
            else:
                with guard._atomic_stream(guard.STATE,binary=True) as handle:
                    handle.write(merged.raw)
            self.parts = merged
