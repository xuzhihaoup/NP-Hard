"""Paired, reference-only perturbations on the ten frozen continuous BM puzzles."""

import argparse
from collections import Counter
from datetime import datetime, timezone
import fcntl
import json
import os
import time

import numpy as np

from continuous_device import decode_task_result
from continuous_ten import ROOT as TEN, SLOTS, read, MODE
from hardware import save, sha
from cram4x4_cim.kaiwu_backend import validate_integer_matrix, normalize_spin_result

ROOT = TEN.parent / "cim-noise-seed20261225"
SEED = 20261225
LEVELS = (0, 2, 4)
REPEATS = 10
BUDGET = 150


def write_json(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=1, ensure_ascii=False, allow_nan=False))
    tmp.replace(path)


def perturb(base, blocks, level, repeat, slot):
    """Symmetric random signs, bounded by two-sided headroom. Leave other edges alone."""
    if level not in LEVELS or not 1 <= repeat <= REPEATS or slot not in SLOTS:
        raise ValueError("unknown trial")
    m = base.astype(np.int32)
    spans = []
    for b in blocks:
        ref = b["stop"] - 1
        sl = slice(b["start"], ref)
        col = m[sl, ref]
        size = np.minimum(level, np.minimum(127 - col, 128 + col))
        rng = np.random.default_rng([SEED, level, repeat, slot, b["index"]])
        shift = size * rng.choice([-1, 1], size=len(col))
        m[sl, ref] = col + shift
        m[ref, sl] = m[sl, ref]
        spans.append(
            dict(
                index=b["index"],
                changed=int(np.count_nonzero(shift)),
                limited=int((size < level).sum()),
                length=len(col),
            )
        )
    return validate_integer_matrix(m, max_spins=1000), spans


def schedule():
    jobs = []
    order = np.random.default_rng([SEED, 0])
    pairs = {slot: read(slot) for slot in SLOTS}
    for rep in range(1, REPEATS + 1):
        # Interleave all three conditions within each round; distinct names even at level 0.
        for pos in order.permutation(15):
            slot = 1 + int(pos) // 3
            level = LEVELS[int(pos) % 3]
            plan, base = pairs[slot]
            m, counts = perturb(base, plan["blocks"], level, rep, slot)
            key = f"r{rep:02d}_b{slot}_a{level}"
            digest = sha(m)
            jobs.append(
                dict(
                    key=key,
                    slot=slot,
                    repeat=rep,
                    level=level,
                    blocks=counts,
                    task_name=f"cbn1_{key}_{digest[:12]}",
                    sha=digest,
                    original=plan["sha"],
                    checkpoint=plan["checkpoint"],
                    width=len(m),
                    mode=MODE,
                )
            )
    if len(jobs) != BUDGET or len({j["task_name"] for j in jobs}) != BUDGET:
        raise ValueError("invalid budget or duplicate task name")
    if len({j["sha"] for j in jobs if j["level"]}) != 100:
        raise ValueError("perturbations must be distinct")
    return jobs


def matrix_for(job):
    plan, base = read(job["slot"])
    m, counts = perturb(base, plan["blocks"], job["level"], job["repeat"], job["slot"])
    if (
        plan["sha"] != job["original"]
        or sha(m) != job["sha"]
        or plan["checkpoint"] != job["checkpoint"]
        or job["blocks"] != counts
        or job["mode"] != MODE
    ):
        raise ValueError("input drift")
    return m


def preflight():
    from continuous_ten import prepare

    for slot, plan, packed in prepare():
        old, base = read(slot)
        assert plan == old and np.array_equal(packed, base)
    jobs = schedule()
    ROOT.mkdir(exist_ok=True)
    path = ROOT / "manifest.json"
    if path.exists() and json.loads(path.read_text()) != jobs:
        raise ValueError("refuse to replace experiment")
    for job in jobs:
        folder = ROOT / job["key"]
        folder.mkdir(exist_ok=True)
        m = matrix_for(job)
        plan, base = read(job["slot"])
        assert np.array_equal(m.T, m) and not m.diagonal().any()
        diff = m.astype(int) - base
        for b in plan["blocks"]:
            ref = b["stop"] - 1
            sl = slice(b["start"], ref)
            assert np.all(np.abs(diff[sl, ref]) <= job["level"])
            diff[sl, ref] = diff[ref, sl] = 0
        assert not diff.any()
        if job["level"] == 0:
            np.testing.assert_array_equal(m, base)
        if not (folder / "input.npz").exists():
            save(folder / "input.npz", matrix=m)
        with np.load(folder / "input.npz") as f:
            np.testing.assert_array_equal(m, f["matrix"])
    if not path.exists():
        write_json(path, jobs)
    print("Ready", len(jobs), Counter(j["level"] for j in jobs), ROOT)


def load_jobs():
    jobs = json.loads((ROOT / "manifest.json").read_text())
    if jobs != schedule():
        raise ValueError("configuration mismatch")
    return jobs


def status(jobs):
    c = Counter()
    for j in jobs:
        folder = ROOT / j["key"]
        state = (
            "saved"
            if (folder / "raw.npz").is_file()
            else "pending"
            if (folder / "started.json").is_file()
            else "new"
        )
        c[state] += 1
        if state == "saved":
            c[f"a{j['level']}"] += 1
    return dict(c)


def logevent(key, event):
    with (ROOT / "events.jsonl").open("a") as fp:
        fp.write(
            json.dumps([datetime.now(timezone.utc).isoformat(), key, event]) + "\n"
        )


def save_rows(j, m, result, source):
    spins = normalize_spin_result(result, len(m))
    folder = ROOT / j["key"]
    if (folder / "raw.npz").exists():
        return
    start = json.loads((folder / "started.json").read_text())
    record = dict(
        task_name=j["task_name"],
        task_mode=MODE,
        matrix_sha256=sha(m),
        result_sha256=sha(spins),
        returned_shape=list(spins.shape),
        source=source,
        requested_device_profile="spqc-1000",
        started=start["time"],
        received=time.time(),
    )
    save(folder / "raw.npz", spins=spins, record=json.dumps(record))
    logevent(j["key"], "saved")


def run(jobs, submit):
    """Submit once per durable ID. Further SDK calls only look up that ID."""
    import kaiwu as kw
    from kaiwu.cim import CIMOptimizer, TaskMode

    with (ROOT / ".runner.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        pending = [j for j in jobs if not (ROOT / j["key"] / "raw.npz").exists()]
        if not pending:
            return
        kw.license.init(os.environ["LICENSE_USER_ID"], os.environ["LICENSE_SDK_CODE"])
        active = {}
        todo = []
        for j in pending:
            if (ROOT / j["key"] / "started.json").exists():
                active[j["key"]] = (j, 0)
            elif submit:
                todo.append(j)
        last_submit = 0
        stopped = False
        start = time.monotonic()
        while active or (todo and not stopped):
            if time.monotonic() - start > 6 * 3600:
                raise TimeoutError("resume with the same manifest")
            now = time.monotonic()
            first = bool(
                todo and not stopped and len(active) < 15 and now >= last_submit + 2
            )
            if first:
                j = todo.pop(0)
            else:
                due = [(t, key) for key, (_, t) in active.items() if t <= now]
                if not due:
                    time.sleep(1)
                    continue
                j = active[min(due)[1]][0]
            key = j["key"]
            folder = ROOT / key
            with np.load(folder / "input.npz") as z:
                m = z["matrix"]
            if sha(m) != j["sha"]:
                raise ValueError("input file drift")
            (folder / "checkpoints").mkdir(exist_ok=True)
            kw.common.CheckpointManager.save_dir = str(folder / "checkpoints")
            opt = CIMOptimizer(
                task_name=j["task_name"], wait=False, task_mode=TaskMode.OPTIMIZATION
            )
            active[key] = (j, now + 40)
            if first:
                if (folder / "started.json").exists():
                    raise RuntimeError("job was already started")
                write_json(
                    folder / "started.json", dict(name=j["task_name"], time=time.time())
                )
                last_submit = now
                logevent(key, "attempt")
            try:
                if first:
                    result = opt.solve(m, negtail_flip=False, sort_solutions=False)
                    logevent(key, "issued")
                    if result is None:
                        continue
                else:
                    reply = opt.get_task_result(m)
                    if isinstance(reply, dict):
                        data = reply.get("data")
                        if str(reply.get("code")) != "0" or not isinstance(data, dict):
                            logevent(key, "query_code_" + str(reply.get("code"))[:10])
                            continue
                        value = data.get("result")
                        if value is None or (
                            isinstance(value, str) and not value.strip()
                        ):
                            logevent(key, "status_" + str(data.get("task_status"))[:20])
                            if data.get("failed_desc"):
                                stopped = True
                                logevent(key, "platform_failure")
                            continue
                    result = decode_task_result(reply, len(m))
                save_rows(j, m, result, "solve" if first else "get_task_result")
                del active[key]
                print(
                    "done",
                    key,
                    "active",
                    len(active),
                    "remaining",
                    len(todo),
                    flush=True,
                )
            except Exception as exc:
                # Never emit signed download links or authentication parameters here.
                msg = str(exc).lower()
                if any(
                    t in msg
                    for t in (
                        "配额",
                        "资源不足",
                        "额度",
                        "quota",
                        "non-standard matrix",
                        "非标准矩阵",
                    )
                ):
                    logevent(key, "resource_error")
                    stopped = True
                else:
                    logevent(
                        key, ("submit_" if first else "query_") + type(exc).__name__
                    )
                active[key] = (j, time.monotonic() + 30)
            if stopped and not active:
                break


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["prepare", "submit", "fetch", "status"])
    a = p.parse_args()
    if a.action == "prepare":
        preflight()
    else:
        jobs = load_jobs()
        if a.action == "status":
            print(status(jobs))
        else:
            run(jobs, a.action == "submit")
