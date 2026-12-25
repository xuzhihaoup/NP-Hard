"""Recover a failed first submission only after confirming the named task does not exist."""

import argparse
import fcntl
import json
import os
import re

from continuous_noise import ROOT, load_jobs, matrix_for, logevent, save_rows


def recover(key):
    import kaiwu as kw
    from kaiwu.cim import CIMOptimizer, TaskMode

    job = next(j for j in load_jobs() if j["key"] == key)
    folder = ROOT / key
    with (folder / ".recovery.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (folder / "raw.npz").exists():
            print("already retrieved")
            return
        matrix = matrix_for(job)
        events = [
            json.loads(line)[2]
            for line in (ROOT / "events.jsonl").read_text().splitlines()
            if key in line
        ]
        if (
            "issued" in events
            or "recovered" in events
            or not any(e.startswith("submit_") for e in events)
            or events.count("query_code_10320") < 2
        ):
            raise RuntimeError("not an unacknowledged submission")
        kw.license.init(os.environ["LICENSE_USER_ID"], os.environ["LICENSE_SDK_CODE"])
        kw.common.CheckpointManager.save_dir = str(folder / "checkpoints")
        opt = CIMOptimizer(
            task_name=job["task_name"], wait=False, task_mode=TaskMode.OPTIMIZATION
        )
        reply = opt.get_task_result(matrix)
        code = str(reply.get("code"))
        msg = str(reply.get("msg", ""))
        print("status", code, re.sub(r"https?://\S+", "[URL]", msg)[:100], flush=True)
        if code != "10320" or not re.search(
            r"不存在|未查询到|没有找到|未找到|not exist|not found|no such", msg, re.I
        ):
            return
        logevent(key, "retry_absent")
        result = opt.solve(matrix, negtail_flip=False, sort_solutions=False)
        logevent(key, "recovered")
        if result is not None:
            save_rows(job, matrix, result, "recovery")
        print("recovered", job["task_name"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("key")
    recover(p.parse_args().key)
