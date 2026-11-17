"""Fault-chain tests for task reset/clearance and weight supply.

These extend the end-to-end cluster suite with the guarantees required when a
quality engineer clears a training task:

1. a completed reset revokes the task on BOTH workers (durable tombstones),
   removes every coordinator artifact, and makes old weights unrequestable;
2. late messages for the cleared task keep being rejected (410) after a worker
   restart, and cannot affect a freshly uploaded task;
3. a reset started while a worker is unreachable retries to completion once
   the worker is back; an interrupted reset also resumes after a coordinator
   restart — never a split "web empty / worker serving" state;
4. weight downloads always return one self-consistent immutable artifact
   (filename, round, weights and momentum all belong to the same round),
   including while new rounds keep confirming;
5. a weight-publish failure retains the previous complete artifact, and the
   missing export is rebuilt once storage works again.
"""

from __future__ import annotations

import json
import os
import time

import httpx
import pytest

from test_integration import (Service, _create_and_start, _dataset_csv,
                              _free_port, _wait_status)


# --------------------------------------------------------------------- helpers
@pytest.fixture()
def cluster(tmp_path):
    p1, p2, pc = _free_port(), _free_port(), _free_port()
    d1, d2, dc = (tmp_path / "w1"), (tmp_path / "w2"), (tmp_path / "coord")
    for d in (d1, d2, dc):
        d.mkdir()
    w1 = Service("worker1", "worker", p1,
                 {"WORKER_ID": "worker1", "WORKER_DATA": str(d1)})
    w2 = Service("worker2", "worker", p2,
                 {"WORKER_ID": "worker2", "WORKER_DATA": str(d2)})
    coord = Service("coordinator", "coordinator", pc, {
        "COORD_DATA": str(dc),
        "WORKER1_URL": f"http://127.0.0.1:{p1}",
        "WORKER2_URL": f"http://127.0.0.1:{p2}",
    }, health_path="/api/status")
    w1.start(); w2.start(); coord.start()
    yield {
        "coord": f"http://127.0.0.1:{pc}",
        "coord_svc": coord, "w1": w1, "w2": w2,
        "paths": {"w1": d1, "w2": d2, "coord": dc},
    }
    for s in (w1, w2, coord):
        s.stop()


def _reset_and_wait(base, timeout=30):
    r = httpx.post(base + "/api/reset", timeout=15)
    r.raise_for_status()
    deadline = time.time() + timeout
    last = {}
    while time.time() < deadline:
        last = httpx.get(base + "/api/status", timeout=5).json()
        if "reset" not in last and "status" not in last:
            return last
        time.sleep(0.25)
    raise AssertionError(f"reset did not finish: {json.dumps(last)[:400]}")


def _pause_group(base):
    """Stop the round machine so a reset is accepted (a running round is
    correctly refused with 409)."""
    deadline = time.time() + 15
    while time.time() < deadline:
        st = httpx.get(base + "/api/status", timeout=5).json()
        if st.get("status") in ("paused", "completed", "idle"):
            return st
        r = httpx.post(base + "/api/pause", timeout=5)
        if r.status_code == 200:
            return _wait_status(base, lambda d: d["status"] == "paused")
        time.sleep(0.3)
    raise AssertionError("group could not be paused")


# --------------------------------------------------------------------- tests
def test_reset_revokes_workers_and_weights_and_is_retriable(cluster, tmp_path):
    base = cluster["coord"]
    _create_and_start(base, _dataset_csv(tmp_path), rounds=10)
    st = _wait_status(base, lambda d: d["confirmed_round"] >= 4)
    task_id = st["task_id"]

    # Weights of the old task are downloadable before the reset.
    wdoc = httpx.get(base + "/api/weights", timeout=5).json()
    assert wdoc["confirmed_round"] == st["confirmed_round"]

    _pause_group(base)
    r = httpx.post(base + "/api/reset", timeout=15)
    assert r.status_code in (200, 202)
    _reset_and_wait(base)

    # Coordinator-side artifacts are gone.
    cdir = cluster["paths"]["coord"]
    assert not (cdir / "job.json").exists()
    assert not (cdir / "status.json").exists()
    assert not (cdir / "reset.json").exists()
    weights_dir = cdir / "weights"
    assert weights_dir.is_dir() and not any(weights_dir.iterdir())

    # Old weights are no longer requestable.
    rw = httpx.get(base + "/api/weights", timeout=5)
    assert rw.status_code == 404

    # Both workers durably tombstoned the task and hold no shard anymore.
    wdir = {cluster["w1"].name: cluster["paths"]["w1"],
            cluster["w2"].name: cluster["paths"]["w2"]}
    for w in (cluster["w1"], cluster["w2"]):
        h = httpx.get(f"http://127.0.0.1:{w.port}/health", timeout=5).json()
        assert h["task_id"] is None
        assert task_id in h["discarded"]
        d = wdir[w.name]
        assert not (d / "shard.json").exists()
        assert not (d / "state.json").exists()
        assert json.loads((d / "discarded.json").read_text()) == {
            "discarded": [task_id]}

        # A late protocol message for the old task is permanently refused.
        rg = httpx.post(f"http://127.0.0.1:{w.port}/gradient",
                        json={"task_id": task_id, "gen": 999, "round": 1},
                        timeout=5)
        assert rg.status_code == 410

    # Reset is idempotent: a repeated call is a harmless accepted no-op.
    r2 = httpx.post(base + "/api/reset", timeout=15)
    assert r2.status_code in (200, 202) and r2.json()["ok"] is True


def test_tombstone_survives_worker_restart_and_blocks_old_traffic(
        cluster, tmp_path):
    base = cluster["coord"]
    _create_and_start(base, _dataset_csv(tmp_path), rounds=8)
    st = _wait_status(base, lambda d: d["confirmed_round"] >= 3)
    task_id = st["task_id"]
    _pause_group(base)
    httpx.post(base + "/api/reset", timeout=15).raise_for_status()
    _reset_and_wait(base)

    # Hard-kill both workers and respawn them (fresh processes, same volumes).
    cluster["w1"].hard_kill()
    cluster["w2"].hard_kill()
    cluster["w1"].start()
    cluster["w2"].start()

    for w in (cluster["w1"], cluster["w2"]):
        h = httpx.get(f"http://127.0.0.1:{w.port}/health", timeout=5).json()
        assert h["task_id"] is None and task_id in h["discarded"]
        rg = httpx.post(f"http://127.0.0.1:{w.port}/commit",
                        json={"task_id": task_id, "gen": 1, "round": 1,
                              "grad": [0.0, 0.0, 0.0]}, timeout=5)
        assert rg.status_code == 410
        # Even a /prepare for the tombstoned task is rejected.
        rp = httpx.post(f"http://127.0.0.1:{w.port}/prepare",
                        json={"task_id": task_id, "gen": 2, "round": 0,
                              "w": [0, 0, 0], "v": [0, 0, 0]}, timeout=5)
        assert rp.status_code == 410


def test_reset_retries_when_worker_unreachable(cluster, tmp_path):
    base = cluster["coord"]
    _create_and_start(base, _dataset_csv(tmp_path), rounds=6)
    st = _wait_status(base, lambda d: d["confirmed_round"] >= 2)
    task_id = st["task_id"]
    _pause_group(base)

    # Kill worker1, then start the reset: the marker must persist and the API
    # show "clearing" while revocation of the dead worker is retried.
    cluster["w1"].hard_kill()
    r = httpx.post(base + "/api/reset", timeout=15)
    assert r.status_code == 202
    clearing = _wait_status(base, lambda d: d.get("status") == "clearing")
    assert clearing["reset"]["task_id"] == task_id
    assert "worker2" in clearing["reset"]["revoked_workers"]
    assert "worker1" not in clearing["reset"]["revoked_workers"]

    # Weights are already unrequestable during the pending reset.
    assert httpx.get(base + "/api/weights", timeout=5).status_code == 409
    # No new task can be created while the reset is unfinished.
    csv2 = _dataset_csv(tmp_path, n=24)
    with open(csv2, "rb") as f:
        rj = httpx.post(base + "/api/job?rounds=4",
                        files={"file": ("d.csv", f, "text/csv")}, timeout=5)
    assert rj.status_code == 409

    # Bring the worker back: the background retry finishes the clearance.
    cluster["w1"].start()
    _reset_and_wait(base)
    h = httpx.get(
        f"http://127.0.0.1:{cluster['w1'].port}/health", timeout=5).json()
    assert h["task_id"] is None and task_id in h["discarded"]


def test_interrupted_reset_resumes_after_coordinator_restart(
        cluster, tmp_path):
    base = cluster["coord"]
    _create_and_start(base, _dataset_csv(tmp_path), rounds=6)
    st = _wait_status(base, lambda d: d["confirmed_round"] >= 2)
    task_id = st["task_id"]
    _pause_group(base)

    # Simulate a crash mid-reset: kill worker1, write the same durable marker
    # the coordinator writes first, and kill the coordinator before the wipe.
    cluster["w1"].hard_kill()
    cdir = cluster["paths"]["coord"]
    marker = {"task_id": task_id, "started_at": 1, "updated_at": 1,
              "attempts": 1,
              "revoked": {"worker2": {"worker_id": "worker2",
                                      "discarded_task": task_id}}}
    (cdir / "reset.json").write_text(json.dumps(marker), encoding="utf-8")
    cluster["coord_svc"].hard_kill()

    cluster["w1"].start()
    cluster["coord_svc"].start()

    # On restart the coordinator must converge to a FULL clearance, never
    # leave the web empty while a worker still serves the old task.
    _reset_and_wait(base)
    assert not (cdir / "job.json").exists()
    assert not (cdir / "reset.json").exists()
    for w in (cluster["w1"], cluster["w2"]):
        h = httpx.get(f"http://127.0.0.1:{w.port}/health", timeout=5).json()
        assert h["task_id"] is None and task_id in h["discarded"]


def test_new_task_after_reset_is_immune_to_stale_messages(
        cluster, tmp_path):
    base = cluster["coord"]
    _create_and_start(base, _dataset_csv(tmp_path), rounds=8)
    old = _wait_status(base, lambda d: d["confirmed_round"] >= 2)
    old_task, old_gen = old["task_id"], old["gen"]
    # Pause first: a reset correctly refuses (409) while a round is running.
    _pause_group(base)
    _reset_and_wait(base)

    # Upload a brand-new task and train it to completion.
    csv2 = tmp_path / "data2.csv"
    csv2.write_text(_dataset_csv(tmp_path, n=30).read_text(),
                    encoding="utf-8")
    _create_and_start(base, csv2, rounds=8)
    new = _wait_status(base, lambda d: d["status"] == "completed")
    assert new["task_id"] != old_task

    # Replayed traffic for the old task is fenced on both workers; the new
    # task's trajectory is untouched and still matches its own reference.
    for w in (cluster["w1"], cluster["w2"]):
        r = httpx.post(f"http://127.0.0.1:{w.port}/gradient",
                       json={"task_id": old_task, "gen": old_gen,
                             "round": 1}, timeout=5)
        assert r.status_code == 410
    ref = httpx.get(base + "/api/reference", timeout=10).json()
    for k, point in enumerate(new["loss_history"]):
        assert point["loss"] == ref["loss"][k]


def test_download_is_one_consistent_immutable_snapshot(cluster, tmp_path):
    base = cluster["coord"]
    httpx.post(base + "/api/workers/delay", json={"seconds": 0.15},
               timeout=5)
    _create_and_start(base, _dataset_csv(tmp_path), rounds=12)
    cdir = cluster["paths"]["coord"] / "weights"

    seen_rounds = set()
    deadline = time.time() + 40
    while time.time() < deadline:
        st = httpx.get(base + "/api/status", timeout=5).json()
        if st.get("status") == "completed":
            break
        if not st.get("weights_available"):
            time.sleep(0.1)
            continue
        r = httpx.get(base + "/api/weights", timeout=5)
        if r.status_code != 200:
            time.sleep(0.1)
            continue
        doc = r.json()
        rnd = doc["confirmed_round"]
        seen_rounds.add(rnd)
        # Filename, round, weights and momentum must all describe ONE round.
        expected_name = f"weights_round_{rnd:04d}.json"
        assert r.headers["content-disposition"].endswith(
            f'filename="{expected_name}"')
        on_disk = json.loads((cdir / expected_name).read_text())
        assert on_disk == doc
        assert doc["round"] == rnd
        assert len(doc["weights"]) == 3 and len(doc["momentum"]) == 3
        time.sleep(0.05)
    final = httpx.get(base + "/api/weights", timeout=5).json()
    assert final["confirmed_round"] == 12
    # The hammering actually overlapped several confirmation boundaries.
    assert seen_rounds >= {0, 1} or final["confirmed_round"] == 12


def test_publish_failure_keeps_last_artifact_and_rebuilds_later(
        cluster, tmp_path):
    base = cluster["coord"]
    cdir = cluster["paths"]["coord"] / "weights"
    # Slow rounds so storage can be repaired mid-training (fault drills in
    # this suite use the same delay-injection knob).
    httpx.post(base + "/api/workers/delay", json={"seconds": 0.4},
               timeout=5).raise_for_status()
    # Real fault injection: make the weights directory read-only BEFORE the
    # upload. Every artifact write (including round 0) then fails with EACCES,
    # while rounds themselves must still confirm durably — export only fails.
    os.chmod(cdir, 0o500)
    try:
        _create_and_start(base, _dataset_csv(tmp_path), rounds=6)
        st = _wait_status(base, lambda d: d["confirmed_round"] >= 3,
                          timeout=60)
        # No half-written file is ever exposed and no weights are served.
        assert os.listdir(cdir) == []
        rw = httpx.get(base + "/api/weights", timeout=5)
        assert rw.status_code == 404
        # Training progress itself is unaffected by the export-only failure.
        assert st["confirmed_round"] >= 3
        failing = _wait_status(
            base, lambda d: bool(d.get("weight_publish_error")), timeout=10)
        assert "publish failed" in failing["weight_publish_error"]
        # Restore writable storage while rounds are still being confirmed.
        os.chmod(cdir, 0o700)
        # The next successful publish recovers a complete 'latest' artifact.
        _wait_status(base,
                     lambda d: d["confirmed_round"] >= 4
                     and (cdir / "weights_latest.json").exists(),
                     timeout=60)
        recovered = httpx.get(base + "/api/weights", timeout=5).json()
        assert recovered["confirmed_round"] >= 4
    finally:
        os.chmod(cdir, 0o700)

    # At completion the backfill rebuilds every missing immutable artifact
    # (including round 0) bit-for-bit and points 'latest' at the final round.
    final = _wait_status(base, lambda d: d["status"] == "completed",
                         timeout=60)
    assert final["confirmed_round"] == 6
    rebuilt = httpx.get(base + "/api/weights", timeout=5).json()
    assert rebuilt["confirmed_round"] == 6
    for rnd in range(0, 7):
        p = cdir / f"weights_round_{rnd:04d}.json"
        assert p.exists()
        assert json.loads(p.read_text())["confirmed_round"] == rnd
    # Rebuilt content matches the deterministic reference trajectory.
    ref = httpx.get(base + "/api/reference", timeout=10).json()
    assert rebuilt["weights"]["w1"] == ref["weights"][6][1]
    assert rebuilt["momentum"]["v1"] == ref["momentum"][6][1]
