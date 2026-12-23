"""Saving predictions and metrics as the run goes, so a stopped run resumes."""
import json
import os
import time


def write_json(path, value):
    part = path.with_name(path.name + ".part")
    part.write_text(json.dumps(value, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(part, path)


def done(out, name):
    """A system is finished once its metrics file exists."""
    return (out / f"{name}.json").exists()


def check_config(out, config):
    """Refuse to mix results made with different settings."""
    path = out / "config.json"
    if path.exists() and json.loads(path.read_text(encoding="utf-8")) != config:
        raise SystemExit(f"{path} was made with other settings; use another --out")
    out.mkdir(parents=True, exist_ok=True)
    write_json(path, config)


def read_records(path):
    """Whole lines only: a line cut off by a stopped run is dropped."""
    records = []
    if path.exists():
        for line in path.read_text(encoding="utf-8").split("\n"):
            try:
                records.append(json.loads(line))
            except ValueError:
                pass
    return records


def predict(path, rows, answer, batch, deadline=float("inf")):
    """Run `answer(rows) -> [dict]` on the rows that have no saved prediction yet.

    Returns the records in row order, or None when the deadline came first.
    """
    records = {r["id"]: r for r in read_records(path)}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records.values()),
                    encoding="utf-8")
    todo = [r for r in rows if r["id"] not in records]
    with open(path, "a", encoding="utf-8") as f:
        for i in range(0, len(todo), batch):
            if time.time() > deadline:
                return None
            chunk = todo[i:i + batch]
            start = time.perf_counter()
            outputs = answer(chunk)
            seconds = (time.perf_counter() - start) / len(chunk)
            for r, output in zip(chunk, outputs):
                records[r["id"]] = {"id": r["id"], **output, "seconds": seconds}
                f.write(json.dumps(records[r["id"]], ensure_ascii=False) + "\n")
            f.flush()
    return [records[r["id"]] for r in rows]
