"""`loom authority migrate`: move a deployment's memory authority from ClickHouse to
Postgres (docs/architecture/authority-migration.md). This build runs the pre-copy and
the status; `server/cli/authority_mover.py` holds the work."""

from __future__ import annotations

import argparse
import os
import sys
from collections.abc import Awaitable
from typing import Any

from server.cli._ch import reads, run_connected, writes

NEXT_PASSWORD_ENV = "LOOM_MIGRATE_NEXT_CH_PASSWORD"


def add_parser(sub: Any) -> None:
    authority = sub.add_parser("authority", help="The deployment's memory authority.")
    asub = authority.add_subparsers(dest="authority_cmd", required=True)
    p = asub.add_parser(
        "migrate",
        help="Move the memory authority from ClickHouse to Postgres. Run it under a "
        "ClickHouse user of its own, with the deployment's LOOM_PG_DSN.",
    )
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--precopy",
        action="store_true",
        help="copy every scope changed since its last copy into Postgres and verify it; "
        "online and repeatable; it writes only its marker and pass event to "
        "ClickHouse",
    )
    mode.add_argument(
        "--status",
        action="store_true",
        help="print the scopes changed since their last copy and the window they predict",
    )
    p.add_argument(
        "--threads",
        type=int,
        default=4,
        help="ClickHouse max_threads for the fingerprint reads (default 4)",
    )
    p.add_argument(
        "--loom-user",
        help="the ClickHouse user the deployment writes as, which --apply fences "
        "(required with --precopy)",
    )
    p.add_argument(
        "--next-user",
        help="the ClickHouse user the deployment starts on after the switch, with its "
        f"password in {NEXT_PASSWORD_ENV} (required with --precopy)",
    )
    p.add_argument(
        "--pg-capacity-gb",
        type=float,
        help="the free space of the Postgres primary, in GB (required with --precopy)",
    )
    p.set_defaults(func=_cmd_migrate)


def _cmd_migrate(args: argparse.Namespace) -> int:
    from server.cli import authority_mover as mover

    if args.threads < 1:
        print("--threads must be at least 1", file=sys.stderr)
        return 2
    try:
        if args.status:
            return run_connected(
                lambda ch: _closing_pg(_status(ch, args)),
                org_free=reads("fingerprints every scope"),
            )
        missing = [
            flag
            for flag, value in (
                ("--loom-user", args.loom_user),
                ("--next-user", args.next_user),
                ("--pg-capacity-gb", args.pg_capacity_gb),
            )
            if value is None
        ]
        if missing:
            print(f"--precopy needs {', '.join(missing)}", file=sys.stderr)
            return 2
        return run_connected(
            lambda ch: _closing_pg(_precopy(ch, args)),
            org_free=writes("copies every org's memory into Postgres"),
        )
    except mover.Refused as e:
        print(f"refused: {e}", file=sys.stderr)
        return 1


async def _closing_pg(work: Awaitable[int]) -> int:
    """`work`, then the Postgres pool it opened closed: under the ClickHouse authority a
    command's shutdown certifies that it holds no Postgres connection."""
    from server.core import pg

    try:
        return await work
    finally:
        await pg.close_pool()


async def _precopy(ch: Any, args: argparse.Namespace) -> int:
    from server.cli import authority_mover as mover
    from server.core import authority_copy

    mover.check_settings()
    recorded = await mover.ch_record(ch)
    await mover.check_no_ttl(ch)
    await mover.check_fenceable(ch, args.loom_user)
    await mover.check_next_user(
        ch, args.loom_user, args.next_user, os.environ.get(NEXT_PASSWORD_ENV, "")
    )
    await mover.check_replicas(ch)
    estimate = await mover.check_capacity(ch, args.pg_capacity_gb)
    await mover.bind_postgres(recorded)
    # Before the copy holds any memory: erasures and redactions reach it from now on.
    await authority_copy.mark(ch, str(recorded["deployment_id"]))
    report = await mover.precopy(ch, args.threads)
    await mover.record_pass(ch, report)
    changed = ", ".join(f"{t} {n}" for t, n in report.changed.items())
    print(
        f"pre-copy: {report.scopes} scopes copied and verified ({changed} changed), "
        f"{report.rows} rows in {report.seconds:.1f} s ({report.rate:.0f} rows/s copied); "
        f"estimated size {estimate / 1e9:.2f} GB"
    )
    return 0


async def _status(ch: Any, args: argparse.Namespace) -> int:
    from server.cli import authority_mover as mover

    await mover.ch_record(ch)
    state = await mover.status(ch, args.threads)
    for table, n in state.changed.items():
        print(f"{table}: {n} scopes changed since their last copy")
    print(f"rows in the changed scopes: {state.rows}")
    print(f"fingerprint pass: {state.fingerprint_seconds:.1f} s")
    if state.predicted_seconds is None:
        print("predicted window: unknown until a pre-copy pass has copied rows")
    else:
        print(
            f"last pass copied {state.last_rate:.0f} rows/s; predicted window: "
            f"{state.predicted_seconds:.0f} s"
        )
    return 0
