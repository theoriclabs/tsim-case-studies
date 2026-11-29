"""Reconcile Stage 1 against Modal's reported per-app usage."""

from __future__ import annotations

import argparse
import asyncio
from datetime import datetime, timedelta, timezone
from decimal import Decimal
import json
import os
import subprocess
import sys

import modal

from .config import RESULTS, load_locked, lock_json

APP_PREFIX = ("inkling2-phase0-", "inkling2-phase1-")


async def h200_usage(started_at, app_ids, run_id):
    observed = datetime.now(timezone.utc)
    start = datetime.fromtimestamp(started_at, timezone.utc).replace(minute=0, second=0, microsecond=0)
    end = observed.replace(minute=0, second=0, microsecond=0) + timedelta(hours=1)
    # Each hourly bucket needs time to arrive in the billing API before it
    # can replace reservations. The current bucket is a reported spend floor.
    through = (observed - timedelta(minutes=5)).replace(minute=0, second=0, microsecond=0)
    async with asyncio.timeout(25):
        report = await modal.Workspace.from_context().billing.report.aio(
            start=start, end=end, resolution="h", tag_names=["inkling2_run"],
        )
    items = [r for r in report if r.object_id in app_ids or r.tags.get("inkling2_run") == run_id]
    return {
        "through": through.timestamp(),
        "covered_usd": sum((r.cost for r in items if r.interval_start < through), Decimal(0)),
        "observed_usd": sum((r.cost for r in items), Decimal(0)),
    }


def stage_apps(start):
    proc = subprocess.run(
        [sys.executable, "-m", "modal", "app", "list", "--json", "--profile",
         os.environ.get("MODAL_PROFILE", "default")],
        check=True, capture_output=True, text=True, timeout=20,
    )
    return {
        row["app_id"]: row for row in json.loads(proc.stdout)
        if row["description"].startswith(APP_PREFIX)
        and datetime.fromisoformat(row["created_at"]) >= start
    }


async def reconcile(output=None):
    path = RESULTS / "budget_ledger.jsonl"
    ledger = [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
    observed = datetime.now(timezone.utc)
    previous = None
    earlier_receipt = {
        "stage1b_modal_billing.json": "stage1_modal_billing.json",
        "stage1c_modal_billing.json": "stage1b_modal_billing.json",
        "stage1_final_modal_billing.json": "stage1c_modal_billing.json",
    }.get(output.name if output else None)
    if earlier_receipt:
        previous, _ = load_locked(RESULTS / earlier_receipt)
    if not ledger:
        result = {"status": "no_modal_dispatches", "total_usd": "0"}
    else:
        times = [datetime.fromtimestamp(row["time"], timezone.utc) for row in ledger]
        start = min(times).replace(minute=0, second=0, microsecond=0)
        end = max(times).replace(minute=0, second=0, microsecond=0) + timedelta(hours=1)
        apps = await asyncio.to_thread(stage_apps, start)
        report = await modal.Workspace.from_context().billing.report.aio(
            start=start, end=end, resolution="h", tag_names=["inkling2_phase", "inkling2_run"],
        )
        items = [r for r in report if r.object_id in apps or (
            r.tags.get("inkling2_phase") in ("phase0", "phase1") and (r.description or "").startswith(APP_PREFIX)
        )]
        active = [k for k, r in apps.items() if r["state"] != "stopped" or int(r["tasks"]) > 0]
        missing = sorted(apps.keys() - {r.object_id for r in items})
        phase_costs: dict[str, Decimal] = {}
        for item in items:
            description = item.description or apps[item.object_id]["description"]
            phase = item.tags.get("inkling2_phase") or description.split("-")[1]
            phase_costs[phase] = phase_costs.get(phase, Decimal(0)) + item.cost
        result = {
            "status": "provider_snapshot" if items and not active and not missing else "partial_provider_report",
            "observed_at": observed.isoformat(),
            "interval_start": start.isoformat(), "interval_end": end.isoformat(),
            "reports_current_hour": end > observed,
            "active_apps": active, "apps_without_usage_rows": missing,
            "stopped_apps": len(apps) - len(active),
            "total_usd": str(sum(phase_costs.values(), Decimal(0))) if items else None,
            "phase_usd": {k: str(v) for k, v in phase_costs.items()},
            "items": [{"id": r.object_id, "app": r.description, "cost_usd": str(r.cost),
                       "resource_usd": {k: str(v) for k, v in r.cost_by_resource.items()}} for r in items],
        }
    if previous and result.get("total_usd") is not None:
        current = output.name.removesuffix("_modal_billing.json")
        result["stage1a_usd"] = previous.get("stage1a_usd", previous["total_usd"])
        for phase in ("stage1b", "stage1c"):
            if f"{phase}_usd" in previous:
                result[f"{phase}_usd"] = previous[f"{phase}_usd"]
        result[f"{current}_usd"] = str(Decimal(result["total_usd"]) - Decimal(previous["total_usd"]))
    lock_json(output or RESULTS / "stage1_modal_billing.json", result)
    print(json.dumps({k: v for k, v in result.items() if k != "items"}))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    stage = parser.add_mutually_exclusive_group()
    stage.add_argument("--stage1b", action="store_true")
    stage.add_argument("--stage1c", action="store_true")
    stage.add_argument("--stage1-final", action="store_true")
    args = parser.parse_args()
    suffix = "stage1_final" if args.stage1_final else "stage1c" if args.stage1c else "stage1b" if args.stage1b else None
    asyncio.run(reconcile(RESULTS / f"{suffix}_modal_billing.json" if suffix else None))
