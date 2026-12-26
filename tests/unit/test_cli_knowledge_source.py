"""`loom knowledge source add|update`: the op body each builds from its flags, and the
refusals it answers on its own, before any request."""

from __future__ import annotations

import argparse
import base64
import io
import json
import shlex
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from loom import _person_only

from server.cli import knowledge_source as cli
from server.core.hashing import sha256_text
from server.knowledge.domain import sources as source_domain
from tests.unit.cli_commands import session_of
from tests.unit.cli_notes import NOTED, NOTES, UNAPPLIED
from tests.unit.knowledge_source_cli import answer_every_call, run_source
from tests.unit.login_session import empty_home, jwt, sign_in

LINK = "https://drive.google.com/drive/folders/1AbCdEfGhIjKlMnOp"


@pytest.fixture
def calls(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, dict[str, Any]]]:
    seen: list[tuple[str, dict[str, Any]]] = []

    def _call(args: Any, op: str, body: dict[str, Any], **_how: Any) -> int:
        seen.append((op, body))
        return 0

    monkeypatch.setattr(cli, "_call", _call)
    return seen


def _args(**kw: Any) -> SimpleNamespace:
    base = {"name": "decks", "kind": "gdrive", "credential_file": "", "dry_run": False}
    base |= {"app_key_file": None, "app_id": None, "installation_id": None}
    base |= {"private_repositories_attested": None}
    base |= {"item_json": [], "link": [], "include": [], "remove_item_json": [], "remove_link": []}
    base |= {"no_mining": False, "mining": None, "paused": None, "read_again": []}
    base |= {"backfill_days": None, "confirm_channel": [], "notice_sha256": None}
    base |= {"meeting_id": [], "recording_links": False, "config": None}
    base |= {"participants_notified": None, "rule_json": []}
    base |= {"retention_days": None, "retention_scope": None, "follow_store": False}
    base |= {"description": None, "tag": None, "add_tag": [], "remove_tag": []}
    base |= {"clear_tags": False, "item_description": [], "item_tag": [], "authority": None}
    base |= {"archived_on": None, "preferred": None}
    base |= {"item": [], "remove_item": [], "kind_option": [], "rolling_days": None}
    base |= {"exclude_data_source": []}
    base |= {"example_json": [], "clear_examples": False}
    base |= {"declared_rps": None, "burst": None, "class_rps": [], "no_rate_budget": None}
    base |= {"recheck_after_s": None, "tier": None, "tier_override_reason": None}
    base |= {"profile_file": None, "apply": False, "json": False, "derivation": None}
    base |= {"mailbox": None, "attest_mailbox": [], "withdraw_attestation": []}
    base |= {"acknowledge_wide_credential": None}
    base |= {"unfurl_host": [], "unfurl_per_item": None, "unfurl_timeout_s": None}
    base |= {"unfurl_max_chars": None, "unfurl_key_pattern": [], "no_unfurl_key_patterns": None}
    base |= {"no_unfurl": None}
    return SimpleNamespace(**(base | kw))


def test_add_sends_its_links_and_the_credential_read_from_its_file(
    tmp_path: Path, calls: list[Any]
) -> None:
    key = tmp_path / "key.json"
    key.write_text(' {"k": 1}\n', encoding="utf-8")
    assert cli._cmd_add(_args(credential_file=str(key), link=[LINK], include=["pdf"])) == 0
    assert calls == [
        (
            "knowledge.source.add",
            {
                "name": "decks",
                "kind": "gdrive",
                "credential": '{"k": 1}',
                "dry_run": False,
                "links": [LINK],
                "include": ["pdf"],
            },
        )
    ]


def test_add_sends_links_and_items_together(tmp_path: Path, calls: list[Any]) -> None:
    key = tmp_path / "key.json"
    key.write_text("k", encoding="utf-8")
    args = _args(credential_file=str(key), link=[LINK], item_json=['{"type": "file", "id": "x"}'])
    assert cli._cmd_add(args) == 0
    [(_, body)] = calls
    assert body["items"] == [{"type": "file", "id": "x"}] and body["links"] == [LINK]


def test_add_names_a_credential_file_it_cannot_read(
    tmp_path: Path, calls: list[Any], capsys: pytest.CaptureFixture[str]
) -> None:
    missing = tmp_path / "missing.json"
    assert cli._cmd_add(_args(credential_file=str(missing), link=[LINK])) == 2
    assert "--credential-file: cannot read" in capsys.readouterr().err and calls == []


def test_update_sends_what_it_adds_and_removes(calls: list[Any]) -> None:
    args = _args(
        item_json=['{"type": "file", "id": "f1"}'],
        remove_link=[LINK],
        include=["docs"],
    )
    assert cli._cmd_update(args) == 0
    assert calls == [
        (
            "knowledge.source.update",
            {
                "name": "decks",
                "add_items": [{"type": "file", "id": "f1"}],
                "add_links": [],
                "remove_items": [],
                "remove_links": [LINK],
                "include": ["docs"],
            },
        )
    ]


@pytest.mark.parametrize("value", ["[1, 2]", "not json", '"a string"'])
def test_an_item_that_is_not_a_json_object_is_refused(
    value: str, tmp_path: Path, calls: list[Any], capsys: pytest.CaptureFixture[str]
) -> None:
    key = tmp_path / "key.json"
    key.write_text("k", encoding="utf-8")
    assert cli._cmd_add(_args(credential_file=str(key), item_json=[value])) == 2
    assert "not a JSON object" in capsys.readouterr().err and calls == []


def test_add_names_a_credential_file_that_is_not_text(
    tmp_path: Path, calls: list[Any], capsys: pytest.CaptureFixture[str]
) -> None:
    key = tmp_path / "key.p12"
    key.write_bytes(b"\xff\xfe\x00")
    assert cli._cmd_add(_args(credential_file=str(key), link=[LINK])) == 2
    assert "not UTF-8 text" in capsys.readouterr().err and calls == []


def test_a_bad_remove_item_names_its_own_flag(
    calls: list[Any], capsys: pytest.CaptureFixture[str]
) -> None:
    assert cli._cmd_update(_args(remove_item_json=["[1]"])) == 2 and calls == []
    assert "--remove-item-json: not a JSON object" in capsys.readouterr().err


def test_an_update_prints_only_its_first_refusal(
    calls: list[Any], capsys: pytest.CaptureFixture[str]
) -> None:
    argv = ["update", "--namespace", "docs", "--name", "decks", "--item-json", "[1]"]
    argv += ["--remove-item", '{"type": "file"}', "--kind-option", "nope=1"]
    assert run_source(argv) == 2 and calls == []
    assert capsys.readouterr().err == "--item-json: not a JSON object: [1]\n"


@pytest.mark.parametrize(
    ("status", "answer", "line"),
    [
        (
            422,
            {"detail": {"code": "BAD_LINK", "message": "unreadable links: x"}},
            "knowledge.source.list → HTTP 422 BAD_LINK: unreadable links: x",
        ),
        (
            0,
            {"detail": "URLError: refused"},
            "knowledge.source.list → no Loom answer: URLError: refused",
        ),
        (502, {"detail": "<html>login</html>"}, "knowledge.source.list → HTTP 502 Bad Gateway"),
        (
            422,
            {"detail": [{"loc": ["body", "links"], "msg": "List should have at most 300 items"}]},
            "knowledge.source.list → HTTP 422 validation_error: body.links: "
            "List should have at most 300 items",
        ),
        # What the server answers for an op: the errors listed on an object, with the
        # count of those it left out.
        (
            422,
            {
                "detail": {
                    "code": "VALIDATION_FAILED",
                    "message": "Input validation failed",
                    "errors": [
                        {"loc": ["links"], "msg": "List should have at most 300 items"},
                        {"loc": ["name"], "msg": "Field required"},
                    ],
                    "errors_more": 3,
                }
            },
            "knowledge.source.list → HTTP 422 VALIDATION_FAILED: links: "
            "List should have at most 300 items; and 4 more not listed",
        ),
    ],
)
def test_a_failed_call_prints_one_line_and_exits_1(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    status: int,
    answer: dict[str, Any],
    line: str,
) -> None:
    monkeypatch.setattr(cli, "connect", lambda args: ("tok", "flag"))
    monkeypatch.setattr(cli, "refused_for_agent", lambda source: False)
    monkeypatch.setattr(cli, "post_op", lambda *a, **kw: (status, answer))
    args = SimpleNamespace(
        token=None,
        org="acme",
        namespace="docs",
        server_url="http://x",
        progress=False,
        unread=False,
    )
    assert cli._cmd_list(args) == 1
    assert capsys.readouterr().err.strip() == line


def test_list_prints_the_rule_the_server_answered(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    rule = {
        "reader_policy": "source_permission_checked",
        "reason": "",
        "stores_copy": True,
        "later_matches": None,
        "limits": ["groups_not_expanded", "link_shares_not_read"],
    }
    answer = {"sources": [{"name": "decks", "kind": "gdrive", "access_rule": rule}]}
    monkeypatch.setattr(cli, "connect", lambda args: ("tok", "flag"))
    monkeypatch.setattr(cli, "refused_for_agent", lambda source: False)
    monkeypatch.setattr(cli, "post_op", lambda *a, **kw: (200, answer))
    args = SimpleNamespace(
        token=None,
        org="acme",
        namespace="docs",
        server_url="http://x",
        progress=False,
        unread=False,
    )
    assert cli._cmd_list(args) == 0
    # The answer is printed whole, so the rule shows with every code the server sent.
    assert json.loads(capsys.readouterr().out)["sources"][0]["access_rule"] == rule


def test_add_with_nothing_to_read_is_refused_before_reading_the_credential(
    calls: list[Any], capsys: pytest.CaptureFixture[str]
) -> None:
    # No key file at all: the refusal comes first.
    assert cli._cmd_add(_args(credential_file="/nonexistent/key.json")) == 2 and calls == []
    assert "give --link, --item or --item-json" in capsys.readouterr().err


def test_a_bad_item_is_refused_before_the_credential_is_read(
    calls: list[Any], capsys: pytest.CaptureFixture[str]
) -> None:
    args = _args(credential_file="/nonexistent/key.json", item_json=["[1]"])
    assert cli._cmd_add(args) == 2 and calls == []
    assert "not a JSON object" in capsys.readouterr().err


def test_assign_sends_each_id_as_an_item_and_no_credential(calls: list[Any]) -> None:
    args = SimpleNamespace(
        name="notes",
        worker_subject="sa:fleet:scout",
        reader="pages",
        ref="notes-1",
        generation=3,
        profile_digest="ab" * 32,
        selection="selected",
        item=["page-1", "page-2"],
        changed_since=False,
        max_documents=None,
        paused=True,
        access=None,
        permission_lag_bound_s=None,
        identity_stream=None,
        identity_kind=None,
        owner_webhook=None,
        derived=None,
        mailbox=None,
        attest_mailbox=[],
        withdraw_attestation=[],
        acknowledge_wide_credential=None,
        preview_sha256="",
        dry_run=False,
    )
    assert cli._cmd_assign(args) == 0
    assert calls == [
        (
            "knowledge.source.worker_assign",
            {
                "name": "notes",
                "worker_subject": "sa:fleet:scout",
                "reader": "pages",
                "ref": "notes-1",
                "generation": 3,
                "profile_digest": "ab" * 32,
                "selection": "selected",
                "changed_since": False,
                "items": [{"id": "page-1"}, {"id": "page-2"}],
                "paused": True,
            },
        )
    ]
    # The server's default stands unless a bound is given.
    args.max_documents = 50
    assert cli._cmd_assign(args) == 0
    assert calls[-1][1]["max_documents"] == 50


def test_assign_sends_access_and_its_bound_only_when_given(calls: list[Any]) -> None:
    """Fails when a run without --access sends one, which would switch or reset a held
    source a pause re-sends, or when the flags are not sent as given."""
    assign = ["assign", "--namespace", "docs", "--name", "notes", "--worker-subject", "sa:w"]
    assign += ["--reader", "pages", "--ref", "notes-1", "--generation", "3"]
    assign += ["--profile-digest", "ab" * 32, "--selection", "selected", "--item", "page-1"]
    assert run_source(assign) == 0
    assert "access" not in calls[-1][1] and "permission_lag_bound_s" not in calls[-1][1]
    assert run_source([*assign, "--access", "mirrored", "--permission-lag-bound-s", "7200"]) == 0
    assert calls[-1][1]["access"] == "mirrored"
    assert calls[-1][1]["permission_lag_bound_s"] == 7200


def test_assign_exits_1_when_the_server_did_not_apply_access(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Fails when an answer whose `ignored_args` names `access`, a server that stores
    no list, exits 0, prints no not-applied line, or does not say that the assignment is
    stored, read by every reader of the namespace until it is run again with --access
    mirrored after the upgrade, which switches it. A dry run stored nothing, so it names
    the field alone."""

    def post(url: str, op: str, request: dict[str, Any], token: str, *_: Any) -> Any:
        return 200, {"name": "notes", "created": True, "ignored_args": ["access"]}

    monkeypatch.setattr(cli, "post_op", post)
    assign = ["assign", "--namespace", "docs", "--org", "acme", "--name", "notes"]
    assign += ["--worker-subject", "sa:w"]
    assign += ["--reader", "pages", "--ref", "notes-1", "--generation", "3"]
    assign += ["--profile-digest", "ab" * 32, "--selection", "selected", "--item", "page-1"]
    assert run_source([*assign, "--access", "mirrored"]) == 1
    err = capsys.readouterr().err
    assert "not applied by this server: access; the server stored the source without it" in err
    assert "Every reader of the namespace reads this source's copies" in err
    assert "run the assignment again with --access mirrored" in err
    assert "try again after the upgrade" not in err
    assert run_source([*assign, "--access", "mirrored", "--dry-run"]) == 1
    err = capsys.readouterr().err
    assert "access" in err and "run the assignment again" not in err


def test_the_mining_flags_send_the_switch_and_no_flag_sends_none(
    tmp_path: Path, calls: list[Any], capsys: pytest.CaptureFixture[str]
) -> None:
    """A flag that sent nothing would leave mining on; an update without a flag that sent
    a value would change a switch nobody named."""
    key = tmp_path / "key.json"
    key.write_text("k", encoding="utf-8")
    add = ["add", "--namespace", "docs", "--name", "decks", "--kind", "gdrive", "--link", LINK]
    add += ["--credential-file", str(key)]
    assert run_source(add) == 0 and "mine_decisions" not in calls[-1][1]
    assert run_source([*add, "--no-mining"]) == 0 and calls[-1][1]["mine_decisions"] is False
    update = ["update", "--namespace", "docs", "--name", "decks"]
    assert run_source([*update, "--link", LINK]) == 0 and "mine_decisions" not in calls[-1][1]
    assert run_source([*update, "--no-mining"]) == 0 and calls[-1][1]["mine_decisions"] is False
    assert run_source([*update, "--mining"]) == 0 and calls[-1][1]["mine_decisions"] is True
    sent = len(calls)
    with pytest.raises(SystemExit) as refused:
        run_source([*update, "--mining", "--no-mining"])
    assert refused.value.code == 2 and len(calls) == sent
    assert "not allowed with" in capsys.readouterr().err


def test_turning_mining_on_prints_the_notice_and_the_command_for_the_waiting_channels(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Fails when an update that turned mining on, with read channels waiting for the
    notice that names it, does not print the hint, the channels, the notice and the
    command that confirms them pinned to that notice; or prints any of it otherwise."""
    import shlex

    from server.core.hashing import sha256_text

    notice = "Loom now reads the public messages of this channel, and a model reads them."
    channels = [
        {"id": "C0000MIN1", "name": "eng-1", "status": "mining_pending_notice"},
        {"id": "C0000READ", "name": "eng-api", "status": "ok"},
    ]
    hint = "Post this notice in each listed channel, then confirm them."
    answer = {"name": "notes", "notice": notice, "channels": channels, "hint": hint}
    answer_every_call(monkeypatch, 200, answer)
    update = ["update", "--namespace", "docs", "--org", "acme", "--name", "notes", "--mining"]
    assert run_source(update) == 0
    err = capsys.readouterr().err.strip().split("\n")
    assert err[:2] == [hint, "#eng-1 (C0000MIN1)"]
    assert notice in err
    again = _command(shlex.split(err[-1])[1:])
    assert again.confirm_channel == ["C0000MIN1"] and again.members_notified
    assert again.notice_sha256 == sha256_text(notice)
    answer_every_call(monkeypatch, 200, answer | {"hint": ""})
    assert run_source(update) == 0
    assert capsys.readouterr().err == ""


def test_remove_without_confirm_sends_nothing(
    calls: list[Any], capsys: pytest.CaptureFixture[str]
) -> None:
    named = ["remove", "--namespace", "fleet-scout", "--name", "notes"]
    with pytest.raises(SystemExit) as refused:
        run_source(named)
    assert refused.value.code == 2 and calls == []
    assert "--confirm" in capsys.readouterr().err
    # With the name typed again the op gets it as `confirm`, to compare for itself.
    assert run_source([*named, "--confirm", "notes"]) == 0
    assert calls == [
        (
            "knowledge.source.remove",
            {"name": "notes", "confirm": "notes", "delete_documents": False},
        )
    ]
    # A mismatch is the op's to refuse, and --delete-documents is sent as given.
    assert run_source([*named, "--confirm", "other", "--delete-documents"]) == 0
    assert calls[-1][1] == {"name": "notes", "confirm": "other", "delete_documents": True}


def test_exclude_sends_each_address_and_remove_lets_them_back(
    calls: list[Any], capsys: pytest.CaptureFixture[str]
) -> None:
    """Fails when `exclude` sends its addresses under the wrong list, drops a repeated
    `--id`, sends both lists, or calls the op with no address."""
    named = ["exclude", "--namespace", "fleet-scout", "--name", "notes"]
    first, second = "source-doc:1:" + "a" * 64, "source-doc:1:" + "b" * 64
    assert run_source([*named, "--id", first, "--id", second]) == 0
    assert run_source([*named, "--id", first, "--remove"]) == 0
    assert calls == [
        ("knowledge.source.exclude", {"name": "notes", "add": [first, second]}),
        ("knowledge.source.exclude", {"name": "notes", "remove": [first]}),
    ]
    with pytest.raises(SystemExit) as refused:
        run_source(named)
    assert refused.value.code == 2 and len(calls) == 2
    assert "--id" in capsys.readouterr().err


SYNC_NOW = ["sync-now", "--namespace", "docs", "--org", "acme", "--name", "decks"]
START = "2026-01-01T00:02:00+00:00"
NEXT_PASS = (
    "starts: at the sync worker's next pass (an assigned source: at its worker subject's "
    "next claim)"
)


@pytest.mark.parametrize(
    ("answer", "starts"),
    [
        # A set time is printed as the server sent it.
        ({"name": "decks", "enabled": True, "starts_after": START}, f"starts: after {START}"),
        # An empty one is no time: the request waits for the pass.
        ({"name": "decks", "enabled": True, "starts_after": ""}, NEXT_PASS),
        # With sync off no time is a start, though the server answered one.
        (
            {"name": "decks", "enabled": False, "starts_after": START},
            "starts: once sync is enabled on the server; the request is recorded and nothing "
            "runs until then",
        ),
    ],
)
def test_sync_now_prints_the_start(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    answer: dict[str, Any],
    starts: str,
) -> None:
    sent = answer_every_call(monkeypatch, 200, answer)
    assert run_source([*SYNC_NOW, "--full"]) == 0
    assert sent == [
        {
            "op": "knowledge.source.sync_now",
            "org": "acme",
            "namespace": "docs",
            "name": "decks",
            "full": True,
        }
    ]
    enabled = "yes" if answer["enabled"] else "no"
    assert capsys.readouterr().out.splitlines() == [
        "source: decks",
        f"sync enabled on the server: {enabled}",
        starts,
    ]
    # Without --full the request asks for the changed documents only.
    assert run_source(SYNC_NOW) == 0 and sent[-1]["full"] is False


def test_sync_now_accept_absent_sends_a_full_acceptance(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Fails when `--accept-absent` sends no acceptance or one that is not a full
    request, when a call without the flag sends the field, when an accepted loss is
    answered with the sentence that the copies are kept, when the sentence of an
    accepted request tells a source worker's registration of a retirement, when a
    server that did not read the field is not named or the field is not, or when a
    source that keeps no copies is told of a retirement."""
    kept = {"name": "decks", "enabled": True, "copies": "kept"}
    sent = answer_every_call(monkeypatch, 200, kept)
    assert run_source([*SYNC_NOW, "--accept-absent"]) == 0
    assert (sent[-1]["full"], sent[-1]["accept_absent"]) == (True, True)
    printed = capsys.readouterr()
    assert printed.err == ""
    # `kept` is the answer of an assigned source and of a registration alike.
    assert printed.out.splitlines()[3:] == [
        "An assigned source's next full sync pass retires every copy its listing no "
        "longer names; a source worker's registration keeps its copies."
    ]
    assert run_source(SYNC_NOW) == 0 and "accept_absent" not in sent[-1]
    assert capsys.readouterr().out.splitlines()[3:] == ["Stored copies are kept."]
    answer_every_call(monkeypatch, 200, kept | {"ignored_args": ["accept_absent"]})
    assert run_source([*SYNC_NOW, "--accept-absent"]) == 0
    printed = capsys.readouterr()
    # A server that did not read the field accepted nothing: its own sentence stands.
    assert printed.out.splitlines()[3:] == ["Stored copies are kept."]
    assert printed.err.splitlines() == [
        "The server that answered holds no retirement: --accept-absent was not read, and "
        "the request is a full sync.",
        "not applied by the server: accept_absent",
    ]
    # A source the sync worker reads answers no `copies` word and holds no retirement.
    answer_every_call(monkeypatch, 200, {"name": "decks", "enabled": True})
    assert run_source([*SYNC_NOW, "--accept-absent"]) == 0
    assert capsys.readouterr().out.splitlines()[3:] == []


def test_list_names_each_held_retirement_on_stderr(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Fails when a source whose sync pass held a retirement is not named with its two
    counts and the command that accepts it, when a source that holds none or an answer
    without the fields is named, when stdout is no longer the op's answer, or when the
    line does not say that the last turn's time cut its absence check."""
    held = {"name": "wiki notes", "sync": {"status": "ok", "absent_held": 500, "copies": 1000}}
    fine = {"name": "decks", "sync": {"status": "ok", "absent_held": 0, "copies": 0}}
    answer = {"sources": [held, fine, {"name": "older", "sync": {"status": "ok"}}]}
    answer_every_call(monkeypatch, 200, answer)
    assert run_source(["list", "--namespace", "team docs", "--org", "acme"]) == 0
    printed = capsys.readouterr()
    assert json.loads(printed.out) == answer
    line = (
        "HELD wiki notes: 500 of 1000 documents are no longer listed and were not retired. "
        "Check the source, then accept the loss: loom knowledge source sync-now "
        "--namespace 'team docs' --name 'wiki notes' --accept-absent "
        "--server-url http://x --org acme"
    )
    assert printed.err.splitlines() == [line]
    # The command prints the op's answer as JSON: the mark of private source text is
    # in that answer, and no line of the commands that word theirs is added to it.
    answer_every_call(monkeypatch, 200, answer | {"mirrored": True})
    assert run_source(["list", "--namespace", "team docs", "--org", "acme"]) == 0
    printed = capsys.readouterr()
    assert json.loads(printed.out) == answer | {"mirrored": True}
    assert printed.err.splitlines() == [line]
    # A turn whose time cut its absence check used any acceptance it started with.
    held["sync"] |= {"cut_reason": "absence_check"}
    answer_every_call(monkeypatch, 200, answer)
    assert run_source(["list", "--namespace", "team docs", "--org", "acme"]) == 0
    cut = line.replace(
        "retired. ",
        "retired. The last turn ran out of time before it checked them, so an acceptance it "
        "started with retired nothing. ",
    )
    assert capsys.readouterr().err.splitlines() == [cut]


def test_sync_now_against_a_server_without_the_field_prints_the_next_pass(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    answer_every_call(monkeypatch, 200, {"name": "decks", "enabled": True})
    assert run_source(SYNC_NOW) == 0
    assert capsys.readouterr().out.splitlines()[-1] == NEXT_PASS


def test_sync_now_prints_a_refusal_as_the_other_source_commands_do(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    refusal = {"detail": {"code": "SOURCE_NOT_FOUND", "message": "no document source 'decks'"}}
    answer_every_call(monkeypatch, 404, refusal)
    assert run_source(SYNC_NOW) == 1
    printed = capsys.readouterr()
    line = "knowledge.source.sync_now → HTTP 404 SOURCE_NOT_FOUND: no document source 'decks'"
    assert printed.err.strip() == line and printed.out == ""


UPDATE = ["update", "--namespace", "docs", "--org", "acme", "--name", "handbook"]


def test_pause_and_resume_send_the_flag_alone(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Fails when a pause sends an item, link or include key beside `paused` (the server
    refuses a worker source any other change), when either prints a profile hint, or when
    the two flags are accepted together."""
    sent = answer_every_call(monkeypatch, 200, {"name": "handbook", "copies": "kept"})
    assert run_source([*UPDATE, "--pause"]) == 0
    assert run_source([*UPDATE, "--resume"]) == 0
    call = {"op": "knowledge.source.update", "org": "acme", "namespace": "docs"}
    assert sent == [
        {**call, "name": "handbook", "paused": True},
        {**call, "name": "handbook", "paused": False},
    ]
    out, err = capsys.readouterr()
    assert out.splitlines() == [
        "handbook: paused. Stored copies are kept and are not served while it is paused.",
        "handbook: resumed. Stored copies are kept.",
    ]
    assert err == ""
    with pytest.raises(SystemExit) as refused:
        run_source([*UPDATE, "--pause", "--resume"])
    assert refused.value.code == 2 and len(sent) == 2


@pytest.mark.parametrize(
    "other",
    [
        ["--link", LINK],
        ["--item-json", '{"type": "file", "id": "f1"}'],
        ["--remove-link", LINK],
        ["--remove-item-json", '{"type": "file", "id": "f1"}'],
        ["--include", "pdf"],
        ["--no-mining"],
    ],
)
def test_pause_with_an_item_flag_is_an_argument_error(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], other: list[str]
) -> None:
    """Fails when a pause beside another change reaches the server, or drops the change."""
    sent = answer_every_call(monkeypatch, 200, {"name": "handbook", "copies": "kept"})
    for flag in ("--pause", "--resume"):
        assert run_source([*UPDATE, flag, *other]) == 2
    assert sent == []
    assert "--pause and --resume are given alone" in capsys.readouterr().err


WITHHELD, DELETED = "2030-01-02T00:00:00+00:00", "2030-01-09T00:00:00+00:00"
EXPIRING = (
    f"Its copies are withheld after {WITHHELD} and deleted on {DELETED} unless it is "
    "resumed and verified."
)


@pytest.mark.parametrize(
    ("copies", "sentence"),
    [
        ({"copies": "kept"}, "Stored copies are kept."),
        (
            {"copies": "expiring", "copies_withheld_at": WITHHELD, "copies_delete_at": DELETED},
            EXPIRING,
        ),
        ({"copies": "retiring"}, "Its stored copies will be removed."),
        ({"copies": "none"}, "Nothing is stored for this source."),
        # A word a later server sends is printed as sent; an empty one prints nothing.
        ({"copies": "archived"}, "archived"),
        ({"copies": ""}, ""),
    ],
)
def test_each_copies_word_prints_its_sentence(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    copies: dict[str, str],
    sentence: str,
) -> None:
    """Fails when a word prints another word's sentence, when `remove` puts the sentence
    on standard output (its JSON would not parse), or when an empty word prints a line."""
    answer = {"name": "handbook", "enabled": True, "starts_after": "", **copies}
    answer_every_call(monkeypatch, 200, answer)
    assert run_source([*UPDATE, "--resume"]) == 0
    assert capsys.readouterr().out.strip() == f"handbook: resumed. {sentence}".strip()
    assert run_source(["sync-now", *UPDATE[1:]]) == 0
    shown = capsys.readouterr().out.splitlines()
    assert shown[3:] == ([sentence] if sentence else []) and len(shown[:3]) == 3
    assert run_source(["remove", *UPDATE[1:], "--confirm", "handbook"]) == 0
    printed = capsys.readouterr()
    assert json.loads(printed.out) == answer
    assert printed.err.strip() == sentence


def test_a_paused_refusal_names_the_resume_command(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Fails when the refusal leaves its reader without the command that resumes the
    source, or names another source or namespace in it."""
    message = (
        "source 'handbook' is paused; resume it with knowledge.source.update "
        "(paused: false), then ask again"
    )
    answer_every_call(monkeypatch, 409, {"detail": {"code": "SOURCE_PAUSED", "message": message}})
    assert run_source(["sync-now", *UPDATE[1:]]) == 1
    printed = capsys.readouterr()
    assert printed.out == "" and printed.err.splitlines() == [
        f"knowledge.source.sync_now → HTTP 409 SOURCE_PAUSED: {message}",
        "Resume it: loom knowledge source update --name handbook --namespace docs --resume "
        "--server-url http://x --org acme",
    ]


@pytest.mark.parametrize("command", [["sync-now"], ["update", "--pause"], ["update", "--resume"]])
def test_a_server_that_cannot_pause_says_not_changed(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], command: list[str]
) -> None:
    """Fails when the refusal of a server that manages no worker source reads as a
    change, or tells its reader that a retry cannot help while a rollout is under way."""
    refusal = {"code": "SOURCE_WORKER_OWNED", "message": "retrying does not change that"}
    answer_every_call(monkeypatch, 422, {"detail": refusal})
    assert run_source([command[0], *UPDATE[1:], *command[1:]]) == 1
    printed = capsys.readouterr()
    assert printed.out == "" and printed.err.strip() == (
        "Not changed: the server that answered does not pause or refresh worker sources "
        "yet. Try again."
    )
    # An item change the server refuses for a worker source keeps the server's line.
    assert run_source([*UPDATE, "--link", LINK]) == 1
    assert "HTTP 422 SOURCE_WORKER_OWNED" in capsys.readouterr().err


ASSIGN = ["assign", "--namespace", "fleet-scout", "--org", "acme", "--name", "notes"]
ASSIGN += ["--worker-subject", "sa:fleet:scout", "--reader", "pages", "--ref", "notes-1"]
ASSIGN += ["--generation", "3", "--profile-digest", "ab" * 32, "--selection", "selected"]
ASSIGN += ["--item", "page-1", "--item", "page-2"]
PREVIEWED = {
    "name": "notes",
    "source_id": "",
    "created": True,
    "changed": True,
    "access_rule": {"reader_policy": "collection_wide", "reason": "", "stores_copy": True},
    "stores_copy": True,
    "includes_later_matches": False,
    "item_count": 2,
}


def test_dry_run_calls_the_preview_operation(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Fails when `--dry-run` sends the assignment, sends the preview another body than
    the assignment gets, or sends both."""
    sent = answer_every_call(monkeypatch, 200, PREVIEWED)
    assert run_source([*ASSIGN, "--dry-run"]) == 0
    assert capsys.readouterr().out.splitlines()[-1] == "Nothing was written."
    assert run_source(ASSIGN) == 0
    preview, assignment = sent
    assert preview.pop("op") == "knowledge.source.worker_assign_preview"
    assert assignment.pop("op") == "knowledge.source.worker_assign"
    assert preview == assignment
    assert preview["items"] == [{"id": "page-1"}, {"id": "page-2"}] and "dry_run" not in preview


@pytest.mark.parametrize(
    ("status", "answer", "code", "line"),
    [
        (404, {"detail": "Not Found"}, 2, "This server cannot preview; nothing was written."),
        (
            405,
            {"detail": "Method Not Allowed"},
            2,
            "This server cannot preview; nothing was written.",
        ),
        (404, {}, 2, "This server cannot preview; nothing was written."),
        (
            404,
            {"detail": {"code": "NAMESPACE_NOT_FOUND", "message": "no namespace 'fleet-scout'"}},
            1,
            "knowledge.source.worker_assign_preview → HTTP 404 NAMESPACE_NOT_FOUND: "
            "no namespace 'fleet-scout'",
        ),
        (
            403,
            {"detail": {"code": "SOURCE_MANAGED_BY_REGISTRANT", "message": "managed by host"}},
            1,
            "knowledge.source.worker_assign_preview → HTTP 403 SOURCE_MANAGED_BY_REGISTRANT: "
            "managed by host",
        ),
    ],
    ids=["no-such-path", "no-such-method", "no-detail", "coded-404", "refusal"],
)
def test_an_unknown_operation_is_reported_as_nothing_written(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    status: int,
    answer: dict[str, Any],
    code: int,
    line: str,
) -> None:
    """Fails when a server that does not serve the preview reads as a refusal of the
    assignment, when a refusal a serving server coded reads as an absent operation, or
    when either sends the assignment after it."""
    sent = answer_every_call(monkeypatch, status, answer)
    assert run_source([*ASSIGN, "--dry-run"]) == code
    printed = capsys.readouterr()
    assert printed.out == "" and printed.err.strip() == line
    assert [call["op"] for call in sent] == ["knowledge.source.worker_assign_preview"]
    # The assignment itself keeps its one line for the same answer.
    assert run_source(ASSIGN) == 1
    assert "cannot preview" not in capsys.readouterr().err


@pytest.mark.parametrize(
    ("answer", "lines"),
    [
        (
            PREVIEWED,
            [
                "Would create source notes.",
                "Read by: every reader of the namespace.",
                "A copy is stored.",
                "Later matches are not included: only the items named are read.",
                "Items named: 2.",
                "Nothing was written.",
            ],
        ),
        (
            PREVIEWED
            | {"created": False, "source_id": "id-1", "includes_later_matches": True}
            | {"item_count": 1},
            [
                "Would change source notes (id id-1).",
                "Read by: every reader of the namespace.",
                "A copy is stored.",
                "Later matches are included: the worker lists the container on each pass.",
                "Items named: 1.",
                "Nothing was written.",
            ],
        ),
        (
            PREVIEWED
            | {"created": False, "changed": False, "source_id": "id-1", "stores_copy": False}
            | {"access_rule": {"reader_policy": "unavailable", "reason": "auth_off"}},
            [
                "Source notes (id id-1) is already as sent: the assignment would write nothing.",
                "Read by: unavailable (auth_off).",
                "No copy is stored.",
                "Later matches are not included: only the items named are read.",
                "Items named: 2.",
                "Nothing was written.",
            ],
        ),
        (
            PREVIEWED | {"access_rule": {"reader_policy": "not_stated"}},
            [
                "Would create source notes.",
                "Read by: not_stated.",
                "A copy is stored.",
                "Later matches are not included: only the items named are read.",
                "Items named: 2.",
                "Nothing was written.",
            ],
        ),
    ],
    ids=["new", "change", "as-sent-other-policy", "policy-without-reason"],
)
def test_each_answer_prints_its_sentences(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    answer: dict[str, Any],
    lines: list[str],
) -> None:
    """Fails when a previewed answer prints as JSON, drops one of its six facts, or
    words a policy other than `collection_wide` as every reader of the namespace."""
    answer_every_call(monkeypatch, 200, answer)
    assert run_source([*ASSIGN, "--dry-run"]) == 0
    printed = capsys.readouterr()
    assert printed.out.splitlines() == lines and printed.err == ""


def test_list_progress_prints_a_row_a_source(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Fails when a source's complete listings, its progress, its rate or its newest good
    pass leaves its row, a listing that ended reads as running, a source whose counts the
    caller is not shown prints a figure, or an older server's answer is printed as a
    table of dashes."""
    progress = {
        "engine": "table",
        "scope": "all",
        "pages_listed": 2,
        "documents_done": 40,
        "documents_total_estimate": 120000,
        "rate_per_hour": 1210,
        "listing_ended_at": "",
    }
    good = [{"ended_at": "2026-03-01T11:00:00+00:00"}, {"ended_at": "2026-03-01T12:00:00+00:00"}]
    sync = {
        "first_full_at": "2026-02-01T08:00:00+00:00",
        "last_full_at": "2026-02-27T08:00:00+00:00",
    }
    orders = {"name": "orders", "sync": sync, "progress": progress, "last_good_pass": good}
    private = {
        "name": "private",
        "progress": {"engine": "native", "scope": "admitted", "documents_done": 7},
    }
    ended = {"engine": "native", "documents_done": 1204, "listing_ended_at": sync["last_full_at"]}
    wiki = {"name": "wiki", "sync": sync, "progress": ended}
    answer_every_call(monkeypatch, 200, {"sources": [orders, private, wiki]})
    assert run_source(["list", "--namespace", "docs", "--org", "acme", "--progress"]) == 0
    printed = capsys.readouterr()
    assert printed.out.splitlines() == [
        "SOURCE   ENGINE  FIRST COMPLETE             LAST COMPLETE              "
        "PROGRESS                                  WRITTEN/H  LAST GOOD PASS",
        "orders   table   2026-02-01T08:00:00+00:00  2026-02-27T08:00:00+00:00  "
        "40 of ~120,000 documents, 2 pages so far  1,210      2026-03-01T12:00:00+00:00",
        "private  native  —                          —                          "
        "—                                         —          —",
        "wiki     native  2026-02-01T08:00:00+00:00  2026-02-27T08:00:00+00:00  "
        "1,204 documents                           —          —",
    ]
    answer_every_call(monkeypatch, 200, {"sources": [{"name": "older", "sync": {"status": "ok"}}]})
    assert run_source(["list", "--namespace", "docs", "--org", "acme", "--progress"]) == 0
    printed = capsys.readouterr()
    assert printed.out == ""
    assert printed.err.splitlines() == [cli._NO_PROGRESS]


def test_progress_words_take_the_singular_for_one() -> None:
    """Fails when a count of one reads as plural, which the dashboard's words do not, or a
    finished listing reads as running once later passes, which list only what changed,
    wrote."""
    one = {"items_done": 1, "items_total": 1, "documents_done": 1, "pages_listed": 1}
    assert cli._progress_words(one) == "1 of 1 item, 1 document, 1 page so far"
    estimated = {"documents_done": 0, "documents_total_estimate": 1}
    assert cli._progress_words(estimated) == "0 of ~1 document so far"
    admitted = {"scope": "admitted", "documents_done": 1}
    assert cli._progress_words(admitted) == "—"
    finished = {"documents_done": 5000, "listing_ended_at": "2026-03-01T12:30:00+00:00"}
    assert cli._progress_words(finished | {"rate_per_hour": 12}) == "5,000 documents"


def test_list_unread_prints_what_each_source_s_last_full_listing_did_not_read(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Fails when a reason's count leaves the row, a count that could not be read is not
    named unknown, a source the answer gives no summary of reads other than dashes, or one
    whose record only platform admins are shown reads as nothing missed."""
    unread = {
        "listing_id": "pass-1",
        "at": "2026-12-01T09:30:00+00:00",
        "counts": {"excluded": 3, "too_large": 1200},
        "uncounted": ["acl_stale"],
    }
    clean = {"listing_id": "pass-2", "at": "2026-12-02T09:30:00+00:00", "counts": {}}
    private = {"listing_id": "", "at": "", "counts": {}, "private_only": True}
    sources = [
        {"name": "design-docs", "unread": unread},
        {"name": "orders", "unread": None},
        {"name": "wiki", "unread": clean},
        {"name": "shares", "unread": private},
    ]
    answer_every_call(monkeypatch, 200, {"sources": sources})
    assert run_source(["list", "--namespace", "docs", "--org", "acme", "--unread"]) == 0
    assert capsys.readouterr().out.splitlines() == [
        "SOURCE       LISTING                    NOT READ",
        "design-docs  2026-12-01T09:30:00+00:00  excluded=3, too_large=1200, acl_stale=unknown",
        "orders       —                          —",
        "wiki         2026-12-02T09:30:00+00:00  none",
        "shares       —                          "
        "platform admins only: every item of the source is private",
    ]


SUITE_LIST = ["list", "--namespace", "docs", "--org", "acme"]
RECORD_RESULTS = (
    "record passing results for a hash with: loom call knowledge.suites.submit_results "
    "--namespace docs --org acme --server http://x --data @results.json "
    "(source_uri, content_sha256); the next sync writes the file"
)


def _suite_held(uri: str, sha: str, state: str = "missing") -> dict[str, Any]:
    """One file a required suite holds, as a source's status serves it."""
    counts = {"passed": 0, "failed": 1 if state == "failed" else 0, "unavailable": 0}
    held = {"source_uri": uri, "suite": "finance", "revision": 3, "state": state}
    return held | counts | {"content_sha256": sha}


def test_source_list_prints_the_held_files_with_their_hashes(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Fails when stdout is no longer the op's answer alone, when a source with held
    files is not named with their count, when a listed file lacks its address, hash,
    suite or state, when the files past the listed ones are not counted, when the
    command that records results is missing or printed once a source, or when a source
    that holds none, or an answer without the fields, prints a line."""
    first, second = "51" * 32, "a7" * 32
    files = [_suite_held("drive/refunds.md", first), _suite_held("drive/tax.md", second, "failed")]
    decks = {"name": "decks", "sync": {"status": "ok", "checks_held": files}}
    decks["sync"]["checks_held_total"] = 5
    wiki = {"name": "wiki", "sync": {"status": "ok", "checks_held": files[:1]}}
    wiki["sync"]["checks_held_total"] = 1
    fine = {"name": "notes", "sync": {"status": "ok", "checks_held": [], "checks_held_total": 0}}
    older = {"name": "older", "sync": {"status": "ok"}}
    answer = {"sources": [decks, fine, wiki, older]}
    answer_every_call(monkeypatch, 200, answer)
    assert run_source(SUITE_LIST) == 0
    printed = capsys.readouterr()
    assert json.loads(printed.out) == answer
    assert printed.err.splitlines() == [
        "decks: 5 file(s) held by a required regression suite",
        f"  drive/refunds.md  {first}  suite finance revision 3  missing",
        f"  drive/tax.md  {second}  suite finance revision 3  failed",
        "  and 3 more",
        "wiki: 1 file(s) held by a required regression suite",
        f"  drive/refunds.md  {first}  suite finance revision 3  missing",
        RECORD_RESULTS,
    ]
    # No held file anywhere: stderr stays empty and stdout is the answer.
    answer = {"sources": [fine, older]}
    answer_every_call(monkeypatch, 200, answer)
    assert run_source(SUITE_LIST) == 0
    printed = capsys.readouterr()
    assert json.loads(printed.out) == answer and printed.err == ""


def test_source_list_prints_no_state_the_server_did_not_serve(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Fails when a held file served with no state (a token narrowed below the
    namespace) is printed with one, or loses its address, hash or suite, or when an
    address that holds a line break or an escape character breaks its line."""
    sha = "51" * 32
    unserved = dict.fromkeys(("passed", "failed", "unavailable"))
    narrowed = _suite_held("drive/refunds.md", sha, "") | unserved
    sync = {"status": "ok", "checks_held": [narrowed], "checks_held_total": 1}
    answer_every_call(monkeypatch, 200, {"sources": [{"name": "decks", "sync": sync}]})
    assert run_source(SUITE_LIST) == 0
    assert capsys.readouterr().err.splitlines() == [
        "decks: 1 file(s) held by a required regression suite",
        f"  drive/refunds.md  {sha}  suite finance revision 3",
        RECORD_RESULTS,
    ]
    sync["checks_held"] = [narrowed | {"source_uri": "drive/a\n\x1b[2Jb.md"}]
    assert run_source(SUITE_LIST) == 0
    assert capsys.readouterr().err.split("\n")[1:3] == [
        f"  drive/a  [2Jb.md  {sha}  suite finance revision 3",
        RECORD_RESULTS,
    ]


def _parsed(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    cli.register_knowledge_source_cli(parser.add_subparsers())
    return parser.parse_args(["source", *argv])


def _held_answer() -> dict[str, Any]:
    """A listing with one source that holds a retirement and one file a suite holds."""
    sync = {"status": "ok", "absent_held": 500, "copies": 1000}
    sync |= {"checks_held": [_suite_held("drive/refunds.md", "51" * 32)], "checks_held_total": 1}
    return {"sources": [{"name": "wiki notes", "sync": sync}]}


def test_the_commands_a_listing_prints_carry_the_options_the_run_was_given(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Fails when the command that accepts a held retirement, or the call that records
    results, printed by a run given a server, a profile and an org, leaves one of them
    out: run as printed it acts on the server, session or org the shell resolves. Fails
    too when the call names no namespace, so it writes to the token's first."""
    home = empty_home(monkeypatch, tmp_path)
    sign_in(home, work=("https://staging.example", jwt({"org": "other"})))
    monkeypatch.setattr(cli, "post_op", lambda *a, **kw: (200, _held_answer()))
    given = ["--server-url", "https://staging.example", "--profile", "work", "--org", "acme"]
    args = _parsed(["list", "--namespace", "team docs", *given])
    assert args.func(args) == 0
    held, _, _, record = capsys.readouterr().err.splitlines()
    again = _parsed(shlex.split(held.split("accept the loss: ")[1])[3:])
    assert (again.server_url, again.profile, again.org) == (given[1], given[3], given[5])
    assert (again.namespace, again.name, again.accept_absent) == ("team docs", "wiki notes", True)
    call = record.split("with: ")[1].split(" (source_uri")[0]
    assert call == (
        "loom call knowledge.suites.submit_results --namespace 'team docs' --org acme "
        "--server https://staging.example --profile work --data @results.json"
    )
    # `loom call` reads the file `--data @` names when it parses.
    (tmp_path / "results.json").write_text("{}", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    assert session_of(call) == ("acme", "https://staging.example", "work")


def test_the_commands_a_listing_prints_name_no_option_the_run_was_not_given(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Fails when a run given no server, profile or org prints one in the command that
    accepts a held retirement or in the call that records results: the server `connect`
    resolved, or the org of the token."""
    home = empty_home(monkeypatch, tmp_path)
    sign_in(home, default=("https://loom.example", jwt({"org": "acme"})))
    monkeypatch.setattr(cli, "post_op", lambda *a, **kw: (200, _held_answer()))
    args = _parsed(["list", "--namespace", "docs"])
    assert args.func(args) == 0
    held, _, _, record = capsys.readouterr().err.splitlines()
    assert held.endswith(
        "accept the loss: loom knowledge source sync-now --namespace docs "
        "--name 'wiki notes' --accept-absent"
    )
    assert record == (
        "record passing results for a hash with: loom call knowledge.suites.submit_results "
        "--namespace docs --data @results.json (source_uri, content_sha256); the next sync "
        "writes the file"
    )


def test_a_signed_in_person_lists_sources_with_no_token_flag(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Fails when the command, run after `loom login` with no flag and no saved token,
    finds no token, or sends the session's token to another server than its own."""
    token = jwt({"org": "acme"})
    sign_in(empty_home(monkeypatch, tmp_path), default=("https://loom.example", token))
    sent: list[tuple[str, str, dict[str, Any], str]] = []

    def post_op(url: str, op: str, body: dict[str, Any], tok: str) -> tuple[int, dict[str, Any]]:
        sent.append((url, op, body, tok))
        return 200, {"sources": []}

    monkeypatch.setattr(cli, "post_op", post_op)
    args = _parsed(["list", "--namespace", "docs"])
    assert args.func(args) == 0
    assert sent == [
        (
            "https://loom.example",
            "knowledge.source.list",
            {"org": "acme", "namespace": "docs"},
            token,
        )
    ]
    assert capsys.readouterr().err == ""


def test_no_token_and_no_org_says_to_sign_in(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    empty_home(monkeypatch, tmp_path)
    monkeypatch.setattr(cli, "post_op", lambda *a, **kw: pytest.fail("a request was made"))
    args = _parsed(["list", "--namespace", "docs"])
    assert args.func(args) == 2
    assert capsys.readouterr().err == "not signed in; run `loom login`, or pass --org\n"
    # The sign-in it names is at the server the run was given.
    args = _parsed(["list", "--namespace", "docs", "--server-url", "https://staging.example"])
    assert args.func(args) == 2
    assert capsys.readouterr().err == (
        "not signed in; run `loom login --server https://staging.example`, or pass --org\n"
    )
    # A token that names no org keeps its own line.
    args = _parsed(["list", "--namespace", "docs", "--token", "opaque"])
    assert args.func(args) == 2
    assert capsys.readouterr().err == "Could not infer org from the token; pass --org.\n"


def test_a_tokenless_401_says_to_sign_in(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Fails when a server that requires a token leaves a person who has none with the
    refusal alone, or when a refused token is told to sign in."""
    empty_home(monkeypatch, tmp_path)
    refusal = {"detail": {"code": "AUTH_REQUIRED", "message": "a token is required"}}
    monkeypatch.setattr(cli, "post_op", lambda *a, **kw: (401, refusal))
    line = "knowledge.source.list → HTTP 401 AUTH_REQUIRED: a token is required"
    args = _parsed(["list", "--namespace", "docs", "--org", "acme"])
    assert args.func(args) == 1
    assert capsys.readouterr().err.splitlines() == [line, "not signed in; run `loom login`"]
    args = _parsed(["list", "--namespace", "docs", "--org", "acme", "--token", "refused"])
    assert args.func(args) == 1
    assert capsys.readouterr().err.splitlines() == [line]


def test_a_held_line_escapes_the_name_the_server_answered(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Fails when a source name that holds a control character reaches the terminal as
    it is, in front of the command or inside it."""
    held = {"name": "wiki\x1b[31m", "sync": {"status": "ok", "absent_held": 5, "copies": 9}}
    answer_every_call(monkeypatch, 200, {"sources": [held]})
    assert run_source(["list", "--namespace", "docs", "--org", "acme"]) == 0
    [line] = capsys.readouterr().err.splitlines()
    assert line.startswith("HELD wiki [31m: 5 of 9 documents") and "\x1b" not in line


def test_the_tier_flags_send_the_tier_and_its_reason_and_update_sends_inherit_as_empty(
    tmp_path: Path, calls: list[Any]
) -> None:
    key = tmp_path / "key.json"
    key.write_text("k", encoding="utf-8")
    add = ["add", "--namespace", "docs", "--name", "decks", "--kind", "gdrive", "--link", LINK]
    add += ["--credential-file", str(key)]
    assert run_source(add) == 0 and "tier" not in calls[-1][1]
    assert run_source([*add, "--tier", "staging", "--tier-override-reason", "drill"]) == 0
    assert (calls[-1][1]["tier"], calls[-1][1]["tier_override_reason"]) == ("staging", "drill")
    update = ["update", "--namespace", "docs", "--name", "decks"]
    assert run_source([*update, "--tier", "inherit"]) == 0
    assert calls[-1] == ("knowledge.source.update", {"name": "decks", "tier": ""})
    with pytest.raises(SystemExit):
        run_source([*add, "--tier", "inherit"])  # an add takes no `inherit`: none is the default


def test_a_tier_is_given_alone(calls: list[Any], capsys: pytest.CaptureFixture[str]) -> None:
    update = ["update", "--namespace", "docs", "--name", "decks", "--tier", "staging"]
    assert run_source([*update, "--link", LINK]) == 2 and calls == []
    assert run_source([*update, "--pause"]) == 2 and calls == []
    assert "--tier and --tier-override-reason are given alone" in capsys.readouterr().err


def test_an_add_refused_for_its_tier_says_how_to_add_it_anyway(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    key = tmp_path / "key.json"
    key.write_text("k", encoding="utf-8")
    message = "source 'decks' has tier 'staging' and this deployment's tier is 'production'."
    refusal = {
        "detail": {
            "code": "VALIDATION_FAILED",
            "message": message,
            "reason": "tier_mismatch",
            "tier": "staging",
            "deployment_tier": "production",
        }
    }
    answer_every_call(monkeypatch, 422, refusal)
    add = ["add", "--namespace", "docs", "--org", "acme", "--name", "decks", "--kind", "gdrive"]
    add += ["--link", LINK, "--credential-file", str(key), "--tier", "staging"]
    assert run_source(add) == 1
    err = capsys.readouterr().err.splitlines()
    assert message in err[0] and err[1] == cli._TIER_OVERRIDE_HINT


def _tier_check(state: str) -> dict[str, Any]:
    return {"state": state, "tier": "staging", "deployment_tier": "production"}


def test_a_mismatch_prints_the_commands_that_resolve_it(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Fails when a source whose sync stopped for its tier is listed with no line, or the
    line names a command that does not act on that namespace's source."""
    sources = [
        {"name": "decks", "sync": {"status": "blocked"}, "tier_check": _tier_check("mismatch")},
        {"name": "wiki", "sync": {"status": "ok"}, "tier_check": _tier_check("override")},
        {"name": "notes", "sync": {"status": "ok"}},
    ]
    answer_every_call(monkeypatch, 200, {"sources": sources})
    assert run_source(["list", "--namespace", "docs", "--org", "acme"]) == 0
    err = capsys.readouterr().err.splitlines()
    tier = [line for line in err if line.startswith("TIER ")]
    assert tier == [
        "TIER decks: tier staging does not match this production deployment; sync stopped. "
        "Set the tier: loom knowledge source update --namespace docs --name decks --tier "
        "inherit --server-url http://x --org acme (or loom knowledge source update "
        "--namespace docs --name decks --tier staging --tier-override-reason '<why>' "
        "--server-url http://x --org acme, a namespace admin)."
    ]
    assert "wiki: tier staging, override recorded for this production deployment" in err
    assert not any("notes" in line for line in err)
    sent = answer_every_call(
        monkeypatch, 200, {"name": "decks", "tier_check": _tier_check("mismatch")}
    )
    update = ["update", "--namespace", "docs", "--org", "acme", "--name", "decks"]
    assert run_source([*update, "--tier", "staging"]) == 0
    assert [(b["op"], b["name"], b["tier"]) for b in sent] == [
        ("knowledge.source.update", "decks", "staging")
    ]
    assert capsys.readouterr().err.startswith("TIER decks: tier staging does not match")


SLACK_LINK = "https://acme.slack.com/archives/C0123ABCD"
NOTICE = "Loom now reads the public messages of this channel."


def _slack_server(
    monkeypatch: pytest.MonkeyPatch, status: int, answer: dict[str, Any]
) -> list[dict[str, Any]]:
    """A server answering every call with `answer`; the bodies sent, in order."""
    sent: list[dict[str, Any]] = []

    def _post(url: str, op: str, body: dict[str, Any], token: str, *a: Any) -> Any:
        sent.append(body)
        return status, answer

    monkeypatch.setattr(cli, "connect", lambda args: ("tok", "flag"))
    monkeypatch.setattr(cli, "refused_for_agent", lambda source: False)
    monkeypatch.setattr(cli, "post_op", _post)
    return sent


def _slack_args(tmp_path: Path, **kw: Any) -> argparse.Namespace:
    key = tmp_path / "app.txt"
    key.write_text("xoxb-1111111111-2222222222-abc\n", encoding="utf-8")
    argv = ["knowledge", "source", "add", "--namespace", "eng docs", "--org", "acme"]
    argv += ["--name", "eng"]
    argv += ["--kind", "slack", "--link", SLACK_LINK, "--credential-file", str(key)]
    argv += kw.pop("extra", [])
    return _command(argv)


def _command(argv: list[str]) -> argparse.Namespace:
    """`argv` of a `loom knowledge source` command, parsed."""
    assert argv[:2] == ["knowledge", "source"], argv
    return _parsed(argv[2:])


def test_a_slack_add_sends_the_attestation_and_the_window(tmp_path: Path, calls: list[Any]) -> None:
    args = _slack_args(tmp_path, extra=["--members-notified", "--backfill-days", "7"])
    assert cli._cmd_add(args) == 0
    [(_, body)] = calls
    assert {k: body[k] for k in ("kind", "links", "members_notified", "backfill_days")} == {
        "kind": "slack",
        "links": [SLACK_LINK],
        "members_notified": True,
        "backfill_days": 7,
    }
    assert body["credential"] == "xoxb-1111111111-2222222222-abc" and body["dry_run"] is False


def test_a_slack_add_without_the_attestation_sends_a_dry_run_and_prints_the_notice(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    sent = _slack_server(monkeypatch, 200, {"notice": NOTICE, "backfill_days": 30})
    args = _slack_args(tmp_path)
    assert cli._cmd_add(args) == 2
    assert [b["dry_run"] for b in sent] == [True] and "members_notified" not in sent[0]
    printed = capsys.readouterr()
    assert printed.out == ""
    lines = printed.err.strip().split("\n")
    assert lines[0].startswith("Tell each channel's members") and NOTICE in lines
    command = shlex.split(lines[-1])
    assert command[:4] == ["loom", "knowledge", "source", "add"]
    again = _command(command[1:])
    assert (again.members_notified, again.backfill_days, again.dry_run) == (True, 30, False)
    assert (again.namespace, again.link, again.credential_file) == (
        "eng docs",
        [SLACK_LINK],
        args.credential_file,
    )


def test_a_slack_dry_run_prints_the_answer_the_notice_and_the_command(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _slack_server(monkeypatch, 200, {"notice": NOTICE, "backfill_days": 30, "dry_run": True})
    assert cli._cmd_add(_slack_args(tmp_path, extra=["--dry-run"])) == 0
    printed = capsys.readouterr()
    assert json.loads(printed.out)["notice"] == NOTICE
    lines = printed.err.strip().split("\n")
    assert lines[0] == "Post this notice in each channel:" and lines[-2] == "Then add the source:"
    assert "--members-notified" in shlex.split(lines[-1]) and "--dry-run" not in lines[-1]


def test_the_private_channel_flags_send_the_kind_options(tmp_path: Path, calls: list[Any]) -> None:
    """Fails when `--private-channels` or `--audience-attested` is not sent as the
    `kind_options` the server reads, or drops a `--kind-option` given beside them."""
    extra = ["--members-notified", "--private-channels", "members"]
    assert cli._cmd_add(_slack_args(tmp_path, extra=extra)) == 0
    extra = ["--members-notified", "--private-channels", "namespace", "--audience-attested"]
    extra += ["--kind-option", "author_tags=true"]
    assert cli._cmd_add(_slack_args(tmp_path, extra=extra)) == 0
    assert [body["kind_options"] for _, body in calls] == [
        {"private_channels": {"access": "members"}},
        {
            "author_tags": True,
            "private_channels": {"access": "namespace"},
            "audience_attested": True,
        },
    ]
    with pytest.raises(SystemExit):
        _slack_args(tmp_path, extra=["--private-channels", "all"])


def test_the_private_team_attestation_flag_sends_the_kind_option(
    tmp_path: Path, calls: list[Any]
) -> None:
    """Fails when `--private-teams-attested` is not sent as the attestation the server
    reads beside the access a `--kind-option` names."""
    key = tmp_path / "key.txt"
    key.write_text("lin_api_unit-test-key\n", encoding="utf-8")
    argv = ["knowledge", "source", "add", "--namespace", "eng", "--org", "acme"]
    argv += ["--name", "tracker", "--kind", "linear", "--item", "team:ENG"]
    argv += ["--credential-file", str(key), "--private-teams-attested"]
    argv += ["--kind-option", 'private_teams:={"access": "namespace"}']
    assert cli._cmd_add(_command(argv)) == 0
    [(_, body)] = calls
    assert body["kind_options"] == {
        "private_teams": {"access": "namespace"},
        "private_teams_attested": True,
    }


def test_the_slack_add_command_printed_again_keeps_the_private_channel_flags(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _slack_server(monkeypatch, 200, {"notice": NOTICE, "backfill_days": 30})
    extra = ["--private-channels", "namespace", "--audience-attested"]
    assert cli._cmd_add(_slack_args(tmp_path, extra=extra)) == 2
    again = _command(shlex.split(capsys.readouterr().err.strip().split("\n")[-1])[1:])
    assert (again.private_channels, again.audience_attested) == ("namespace", True)


def test_the_slack_add_command_printed_again_keeps_the_retention_flags(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    sent = _slack_server(monkeypatch, 200, {"notice": NOTICE, "backfill_days": 30})
    extra = ["--retention-days", "30", "--retention-scope", "discussions"]
    assert cli._cmd_add(_slack_args(tmp_path, extra=extra)) == 2
    assert sent[0]["retention"] == {"retention_days": 30, "retention_scope": "discussions"}
    again = _command(shlex.split(capsys.readouterr().err.strip().split("\n")[-1])[1:])
    assert (again.retention_days, again.retention_scope) == (30, "discussions")


def test_the_slack_add_command_printed_again_keeps_the_profile_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    sent = _slack_server(monkeypatch, 200, {"notice": NOTICE, "backfill_days": 30})
    path = _profile_file(tmp_path)
    assert cli._cmd_add(_slack_args(tmp_path, extra=["--profile-file", path])) == 2
    assert sent[0]["profile"] == PROFILE
    again = _command(shlex.split(capsys.readouterr().err.strip().split("\n")[-1])[1:])
    assert again.profile_file == path


def test_an_attested_slack_dry_run_still_prints_the_notice(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    sent = _slack_server(monkeypatch, 200, {"notice": NOTICE, "backfill_days": 30})
    args = _slack_args(tmp_path, extra=["--dry-run", "--members-notified"])
    assert cli._cmd_add(args) == 0
    assert sent[0]["dry_run"] is True and sent[0]["members_notified"] is True
    lines = capsys.readouterr().err.strip().split("\n")
    assert lines[0] == "Post this notice in each channel:" and NOTICE in lines


def test_the_add_command_printed_again_escapes_the_window_the_server_answered(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Fails when the window an answer names is printed in the command with its exact
    bytes: a control character in it reaches the terminal on the line the person
    copies. The words the run was given stay exact."""
    _slack_server(monkeypatch, 200, {"notice": NOTICE, "backfill_days": "3 0\x1b[31m"})
    args = _slack_args(tmp_path, extra=["--no-mining"])
    assert cli._cmd_add(args) == 2
    line = capsys.readouterr().err.strip().split("\n")[-1]
    assert "\x1b" not in line
    command = shlex.split(line)
    assert command[-3:] == ["--backfill-days", "3 0\\x1b[31m", "--members-notified"]
    assert command[command.index("--credential-file") + 1] == args.credential_file
    assert "--no-mining" in command


FOLLOW_JSON = '{"type": "follow", "include": ["eng-*"]}'


def _follow_args(tmp_path: Path, *extra: str) -> argparse.Namespace:
    """A Slack add of a follow item alone."""
    key = tmp_path / "app.txt"
    key.write_text("xoxb-1111111111-2222222222-abc\n", encoding="utf-8")
    argv = ["knowledge", "source", "add", "--namespace", "eng docs", "--org", "acme"]
    argv += ["--name", "eng", "--kind", "slack", "--item-json", FOLLOW_JSON]
    return _command([*argv, "--credential-file", str(key), *extra])


def test_a_slack_add_of_a_follow_item_alone_asks_no_attestation_and_names_inspect(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    sent = _slack_server(monkeypatch, 200, {"name": "eng", "backfill_days": 30})
    assert cli._cmd_add(_follow_args(tmp_path, "--members-notified")) == 0
    [body] = sent
    assert body["dry_run"] is False and "members_notified" not in body
    assert body["items"] == [{"type": "follow", "include": ["eng-*"]}]
    err = capsys.readouterr().err.strip().split("\n")[-1]
    said, _, command = err.partition("Waiting channels appear after the first sync: ")
    assert said == "Nothing is read until each channel's notice is confirmed. "
    again = _command(shlex.split(command)[1:])
    assert (again.name, again.namespace) == ("eng", "eng docs")
    assert shlex.split(command)[:4] == ["loom", "knowledge", "source", "inspect"]


def test_a_dry_run_of_a_follow_item_alone_prints_the_add_without_the_attestation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    answer = {"name": "eng", "backfill_days": 30, "dry_run": True, "notice": NOTICE}
    sent = _slack_server(monkeypatch, 200, answer)
    assert cli._cmd_add(_follow_args(tmp_path, "--dry-run")) == 0
    assert [b["dry_run"] for b in sent] == [True] and "members_notified" not in sent[0]
    printed = capsys.readouterr()
    assert json.loads(printed.out)["dry_run"] is True
    lines = printed.err.strip().split("\n")
    assert lines[0] == "Then add the source:" and NOTICE not in printed.err
    again = _command(shlex.split(lines[1])[1:])
    assert (again.members_notified, again.dry_run, again.backfill_days) == (None, False, 30)
    assert again.item_json == [FOLLOW_JSON]
    assert lines[2].startswith("After the add, nothing is read until each channel's notice")


def test_a_follow_item_with_a_channel_takes_the_notice_path_and_keeps_the_follow_item(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Fails when an add that names a channel beside the follow item is sent without the
    attestation, or when its rerun command drops the follow item."""
    sent = _slack_server(monkeypatch, 200, {"notice": NOTICE, "backfill_days": 30})
    channel = '{"type": "channel", "id": "C0123ABCD"}'
    assert cli._cmd_add(_follow_args(tmp_path, "--item-json", channel)) == 2
    assert [b["dry_run"] for b in sent] == [True] and "members_notified" not in sent[0]
    lines = capsys.readouterr().err.strip().split("\n")
    assert lines[0].startswith("Tell each channel's members") and NOTICE in lines
    again = _command(shlex.split(lines[-1])[1:])
    assert again.item_json == [FOLLOW_JSON, channel] and again.members_notified is True
    # Its dry run prints the notice to post and the add command with the attestation.
    assert cli._cmd_add(_follow_args(tmp_path, "--link", SLACK_LINK, "--dry-run")) == 0
    lines = capsys.readouterr().err.strip().split("\n")
    assert lines[0] == "Post this notice in each channel:" and NOTICE in lines
    command = shlex.split(lines[-1])
    assert command[-1] == "--members-notified" and "--dry-run" not in command
    assert _command(command[1:]).item_json == [FOLLOW_JSON]


def test_the_attestation_help_names_what_it_covers() -> None:
    """Fails when the help says a call without --members-notified always prints the
    notice: a follow item alone needs none, and a confirmation does."""
    parser = argparse.ArgumentParser()
    cli.register_knowledge_source_cli(parser.add_subparsers())
    source = parser._subparsers._group_actions[0].choices["source"]  # type: ignore[union-attr]
    for command in ("add", "update"):
        help_text = source._subparsers._group_actions[0].choices[command].format_help()  # type: ignore[union-attr]
        text = " ".join(help_text.split())
        assert "each channel the call adds, reads again or confirms, or whose window it" in text
        assert "a dry run of such a call prints it either way" in text
        assert "a call without it" not in text


def test_an_update_sends_the_confirmed_channels_and_the_notice_s_hash(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sent = _slack_server(monkeypatch, 200, {"name": "eng", "confirmed": ["C0000ENG1"]})
    argv = ["knowledge", "source", "update", "--namespace", "eng", "--org", "acme", "--name", "eng"]
    argv += ["--confirm-channel", "C0000ENG1", "--confirm-channel", "C0000ENG2"]
    argv += ["--notice-sha256", "ab" * 32, "--members-notified"]
    assert cli._cmd_update(_command(argv)) == 0
    [body] = sent
    assert body["confirm_channels"] == ["C0000ENG1", "C0000ENG2"]
    assert (body["expected_notice_sha256"], body["members_notified"]) == ("ab" * 32, True)


def test_an_update_refuses_an_abbreviated_flag(capsys: pytest.CaptureFixture[str]) -> None:
    """Fails when `--confirm` is read as `--confirm-channel`, which starts reading a
    channel: every flag of `update` is spelled out."""
    argv = ["knowledge", "source", "update", "--namespace", "eng", "--name", "eng"]
    with pytest.raises(SystemExit) as e:
        _command([*argv, "--confirm", "C0000ENG1"])
    assert e.value.code == 2
    assert "unrecognized arguments: --confirm C0000ENG1" in capsys.readouterr().err


def test_an_update_confirming_over_100_channels_sends_nothing(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    sent = _slack_server(monkeypatch, 200, {"name": "eng"})
    argv = ["knowledge", "source", "update", "--namespace", "eng", "--org", "acme", "--name", "eng"]
    for n in range(101):
        argv += ["--confirm-channel", f"C{n:08d}"]
    assert cli._cmd_update(_command([*argv, "--members-notified"])) == 2 and sent == []
    assert "--confirm-channel: at most 100 a run" in capsys.readouterr().err


def test_a_confirmation_refused_for_channels_no_longer_waiting_prints_the_others(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    gone = [{"id": "C0000ENG2", "name": "eng-web", "follow": "stopped"}]
    refusal = {"code": "BAD_CONFIG", "reason": "not_pending", "channels": gone}
    _slack_server(monkeypatch, 422, {"detail": refusal | {"message": "confirm_channels: …"}})
    argv = ["knowledge", "source", "update", "--namespace", "eng", "--org", "acme", "--name", "eng"]
    argv += ["--confirm-channel", "C0000ENG1", "--confirm-channel", "c0000eng2"]
    argv += ["--notice-sha256", "ab" * 32, "--members-notified"]
    assert cli._cmd_update(_command(argv)) == 1
    lines = capsys.readouterr().err.strip().split("\n")
    assert lines[-2] == "Confirm the others with:"
    again = _command(shlex.split(lines[-1])[1:])
    assert again.confirm_channel == ["C0000ENG1"] and again.notice_sha256 == "ab" * 32
    assert again.members_notified is True


def test_a_confirmation_without_the_attestation_prints_the_notice_and_the_command(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Fails when the command printed for the rerun leaves the printed notice unpinned: a
    notice changed before the rerun would be confirmed though its members never saw it."""
    refusal = {"code": "BAD_CONFIG", "reason": "members_not_notified", "notice": NOTICE}
    _slack_server(monkeypatch, 422, {"detail": refusal | {"message": "members_notified: …"}})
    argv = ["knowledge", "source", "update", "--namespace", "eng", "--org", "acme", "--name", "eng"]
    argv += ["--confirm-channel", "C0000ENG1"]
    assert cli._cmd_update(_command(argv)) == 1
    lines = capsys.readouterr().err.strip().split("\n")
    assert NOTICE in lines
    again = _command(shlex.split(lines[-1])[1:])
    assert again.confirm_channel == ["C0000ENG1"] and again.members_notified is True
    assert again.notice_sha256 == sha256_text(NOTICE)
    # A hash the run pinned is kept.
    assert cli._cmd_update(_command([*argv, "--notice-sha256", "ab" * 32])) == 1
    again = _command(shlex.split(capsys.readouterr().err.strip().split("\n")[-1])[1:])
    assert again.notice_sha256 == "ab" * 32


def _resolving(monkeypatch: pytest.MonkeyPatch, url: str) -> None:
    """`connect` setting `args.server_url` to `url`, as one resolved from the environment,
    and keeping the server the run was given, as the real one does."""

    def _connect(args: argparse.Namespace) -> tuple[str, str]:
        if not hasattr(args, "server_url_given"):
            args.server_url_given = args.server_url
        args.server_url = url
        return "tok", "env"

    monkeypatch.setattr(cli, "connect", _connect)


def test_the_add_command_printed_again_names_no_server_it_resolved(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _slack_server(monkeypatch, 200, {"notice": NOTICE, "backfill_days": 30})
    _resolving(monkeypatch, "https://user:secret@loom.example")
    assert cli._cmd_add(_slack_args(tmp_path)) == 2
    err = capsys.readouterr().err
    command = shlex.split(err.strip().split("\n")[-1])
    assert "secret" not in err and "--server-url" not in command
    assert command[-1] == "--members-notified"


def test_the_update_command_printed_again_keeps_a_typed_server_only(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    refusal = {"code": "BAD_CONFIG", "reason": "members_not_notified", "notice": NOTICE}
    _slack_server(monkeypatch, 422, {"detail": refusal | {"message": "members_notified: …"}})
    _resolving(monkeypatch, "https://user:secret@loom.example")
    argv = ["knowledge", "source", "update", "--namespace", "eng", "--org", "acme", "--name", "eng"]
    assert cli._cmd_update(_command([*argv, "--link", SLACK_LINK])) == 1
    err = capsys.readouterr().err
    assert "secret" not in err and "--server-url" not in err
    typed = [*argv, "--server-url", "https://loom.example", "--link", SLACK_LINK]
    assert cli._cmd_update(_command(typed)) == 1
    command = shlex.split(capsys.readouterr().err.strip().split("\n")[-1])
    assert _command(command[1:]).server_url == "https://loom.example"
    # A typed address is printed without its `user:password@`.
    typed = [*argv, "--server-url", "https://user:secret@loom.example", "--link", SLACK_LINK]
    assert cli._cmd_update(_command(typed)) == 1
    err = capsys.readouterr().err
    assert "secret" not in err
    command = shlex.split(err.strip().split("\n")[-1])
    assert _command(command[1:]).server_url == "https://loom.example"


def test_a_dry_run_without_a_notice_says_so_and_offers_no_command(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _slack_server(monkeypatch, 200, {"notice": "", "backfill_days": 30})
    assert cli._cmd_add(_slack_args(tmp_path)) == 1
    assert capsys.readouterr().err.strip() == "Loom could not build the notice. Check again."


def test_an_update_answered_with_the_notice_prints_it_and_the_command(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    refusal = {"code": "BAD_CONFIG", "reason": "members_not_notified", "notice": NOTICE}
    _slack_server(monkeypatch, 422, {"detail": refusal | {"message": "members_notified: …"}})
    argv = ["knowledge", "source", "update", "--namespace", "eng", "--org", "acme", "--name", "eng"]
    args = _command([*argv, "--link", SLACK_LINK, "--token", "secret-token"])
    assert cli._cmd_update(args) == 1
    lines = capsys.readouterr().err.strip().split("\n")
    assert lines[0].startswith("Tell each channel's members") and NOTICE in lines
    command = shlex.split(lines[-1])
    assert command[-1] == "--members-notified" and "secret-token" not in lines[-1]
    assert _command(command[1:]).link == [SLACK_LINK]


def test_an_update_sends_the_attestation(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    sent = _slack_server(monkeypatch, 200, {"name": "eng"})
    argv = ["knowledge", "source", "update", "--namespace", "eng", "--org", "acme", "--name", "eng"]
    assert cli._cmd_update(_command([*argv, "--link", SLACK_LINK, "--members-notified"])) == 0
    assert sent[0]["members_notified"] is True and sent[0]["add_links"] == [SLACK_LINK]


def test_an_attestation_an_older_server_did_not_apply_ends_with_1(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _slack_server(monkeypatch, 200, {"name": "eng", "ignored_args": ["members_notified"]})
    argv = ["knowledge", "source", "update", "--namespace", "eng", "--org", "acme", "--name", "eng"]
    assert cli._cmd_update(_command([*argv, "--link", SLACK_LINK, "--members-notified"])) == 1
    # An update can be sent again once the server reads the field.
    assert capsys.readouterr().err.strip() == (
        "not applied by this server: members_notified; try again after the upgrade"
    )


UPDATE_ENG = ["knowledge", "source", "update", "--namespace", "eng", "--org", "acme"]
UPDATE_ENG += ["--name", "eng"]


def test_an_update_sends_each_channel_to_read_again(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    sent = _slack_server(monkeypatch, 200, {"name": "eng"})
    again = ["--read-again", "C0123ABCD", "--read-again", "C0456EFGH"]
    assert cli._cmd_update(_command([*UPDATE_ENG, *again, "--members-notified"])) == 0
    assert sent[0]["read_again"] == ["C0123ABCD", "C0456EFGH"]
    assert sent[0]["members_notified"] is True
    # Read again is a change of its own: --pause refuses it before any call.
    assert cli._cmd_update(_command([*UPDATE_ENG, *again[:2], "--pause"])) == 2
    assert len(sent) == 1


def test_a_read_again_without_the_attestation_prints_the_notice_and_the_command(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    refusal = {"code": "BAD_CONFIG", "reason": "members_not_notified", "notice": NOTICE}
    _slack_server(monkeypatch, 422, {"detail": refusal | {"message": "members_notified: …"}})
    again = ["--read-again", "C0123ABCD", "--read-again", "C0456EFGH"]
    assert cli._cmd_update(_command([*UPDATE_ENG, *again])) == 1
    lines = capsys.readouterr().err.strip().split("\n")
    assert lines[0].startswith("Tell each channel's members") and NOTICE in lines
    command = shlex.split(lines[-1])
    assert command[-1] == "--members-notified"
    assert _command(command[1:]).read_again == ["C0123ABCD", "C0456EFGH"]


def test_a_read_again_an_older_server_did_not_apply_ends_with_1(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _slack_server(monkeypatch, 200, {"name": "eng", "ignored_args": ["read_again"]})
    argv = [*UPDATE_ENG, "--read-again", "C0123ABCD", "--members-notified"]
    assert cli._cmd_update(_command(argv)) == 1
    assert capsys.readouterr().err.strip() == (
        "not applied by this server: read_again; try again after the upgrade"
    )


def test_a_backfill_window_past_the_bound_is_an_argument_error(
    tmp_path: Path, calls: list[Any], capsys: pytest.CaptureFixture[str]
) -> None:
    for argv in (
        ["add", "--namespace", "eng", "--name", "eng", "--kind", "slack", "--link", SLACK_LINK],
        ["update", "--namespace", "eng", "--name", "eng"],
    ):
        for days in ("3651", "-1", "ten"):
            with pytest.raises(SystemExit) as refused:
                run_source([*argv, "--backfill-days", days])
            assert refused.value.code == 2
            assert "backfill days are 0 to 3,650" in capsys.readouterr().err
    assert calls == []
    args = _slack_args(tmp_path, extra=["--members-notified", "--backfill-days", "3650"])
    assert cli._cmd_add(args) == 0
    assert calls[0][1]["backfill_days"] == 3650


def test_an_update_sends_the_backfill_window(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    sent = _slack_server(monkeypatch, 200, {"name": "eng", "backfill_days": 3650})
    assert cli._cmd_update(_command([*UPDATE_ENG, "--backfill-days", "3650"])) == 0
    assert sent[0]["backfill_days"] == 3650 and "members_notified" not in sent[0]
    # A new window is a change of its own: --pause refuses it before any call.
    assert cli._cmd_update(_command([*UPDATE_ENG, "--backfill-days", "60", "--pause"])) == 2
    assert len(sent) == 1


def test_a_wider_window_without_the_attestation_prints_the_notice_and_the_command(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    refusal = {"code": "BAD_CONFIG", "reason": "members_not_notified", "notice": NOTICE}
    _slack_server(monkeypatch, 422, {"detail": refusal | {"message": "members_notified: …"}})
    assert cli._cmd_update(_command([*UPDATE_ENG, "--backfill-days", "400"])) == 1
    lines = capsys.readouterr().err.strip().split("\n")
    assert lines[0].startswith("Tell each channel's members") and NOTICE in lines
    again = _command(shlex.split(lines[-1])[1:])
    assert (again.backfill_days, again.members_notified) == (400, True)


def test_a_backfill_window_an_older_server_did_not_apply_ends_with_1(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _slack_server(monkeypatch, 200, {"name": "eng", "ignored_args": ["backfill_days"]})
    assert cli._cmd_update(_command([*UPDATE_ENG, "--backfill-days", "10"])) == 1
    assert capsys.readouterr().err.strip() == (
        "not applied by this server: backfill_days; try again after the upgrade"
    )


def _slack_source(sync: dict[str, Any], channels: list[dict[str, Any]]) -> dict[str, Any]:
    return {"name": "eng", "kind": "slack", "sync": sync, "channels": channels}


def _list_lines(monkeypatch: pytest.MonkeyPatch, capsys: Any, *sources: Any) -> list[str]:
    _slack_server(monkeypatch, 200, {"sources": list(sources)})
    argv = ["knowledge", "source", "list", "--namespace", "eng", "--org", "acme"]
    assert cli._cmd_list(_command(argv)) == 0
    return capsys.readouterr().err.strip().split("\n")


def test_list_says_how_far_a_slack_source_follows_slack(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    now = datetime.now(UTC).replace(microsecond=0)
    walked = (now - timedelta(hours=20)).isoformat()
    replies = (now - timedelta(hours=3)).isoformat()
    sync = {"slack_changes_reflected_at": walked, "slack_reply_edits_reflected_at": replies}
    lines = _list_lines(monkeypatch, capsys, _slack_source(sync, []))
    assert lines == [f"eng: Slack deletions and edits reflected up to {walked}"]
    old = (now - timedelta(hours=27)).isoformat()
    sync["slack_reply_edits_reflected_at"] = old
    lines = _list_lines(monkeypatch, capsys, _slack_source(sync, []))
    assert lines == [f"eng: Behind: Slack deletions and edits since {old} may still show in Loom"]
    # Before every channel was read again once, no line; nor for another kind.
    sync["slack_changes_reflected_at"] = ""
    other = {"name": "decks", "kind": "gdrive", "sync": {"status": "rate_limited"}}
    assert _list_lines(monkeypatch, capsys, _slack_source(sync, []), other) == [""]


def test_list_says_how_many_followed_channels_wait_for_their_notice(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    since = "2026-12-14T09:00:00+00:00"
    source = _slack_source({}, [{"id": "C0000ENG1", "follow": "pending_notice"}])
    source["follow"] = {"pending": 3, "oldest_pending_since": since}
    [line] = _list_lines(monkeypatch, capsys, source)
    said, _, command = line.partition("; see: ")
    assert said == f"eng: 3 channels wait for their notice, the oldest since {since}"
    assert _command(shlex.split(command)[1:]).name == "eng"
    source["follow"]["pending"] = 1
    [line] = _list_lines(monkeypatch, capsys, source)
    assert line.startswith(f"eng: 1 channel waits for its notice since {since}; see: ")
    # None waits, or an older server's answer: no line.
    for follow in ({"pending": 0}, None):
        source["follow"] = follow
        assert _list_lines(monkeypatch, capsys, source) == [""]


def test_list_says_how_many_channels_the_propose_item_offered_and_awaits_the_app_for(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    source = _slack_source({}, [])
    source["propose"] = {"include": ["eng-*"], "proposed": 2, "awaiting": 1}
    [line] = _list_lines(monkeypatch, capsys, source)
    said, _, command = line.partition("; see: ")
    assert said == "eng: 2 channels proposed, 1 awaiting the app"
    assert shlex.split(command)[:4] == ["loom", "knowledge", "source", "inspect"]
    source["propose"] = {"proposed": 1, "awaiting": 0}
    [line] = _list_lines(monkeypatch, capsys, source)
    assert line.startswith("eng: 1 channel proposed, 0 awaiting the app; see: ")
    # A confirmed offer the app is in waits for a place, which the line counts apart.
    source["propose"] = {"proposed": 0, "awaiting": 0, "awaiting_place": 2}
    [line] = _list_lines(monkeypatch, capsys, source)
    assert line.startswith(
        "eng: 0 channels proposed, 0 awaiting the app, 2 awaiting a place under the follow "
        "limit; see: "
    )
    # Nothing offered, a caller shown no count, or an older server's answer: no line.
    for propose in ({"proposed": 0, "awaiting": 0}, None):
        source["propose"] = propose
        assert _list_lines(monkeypatch, capsys, source) == [""]


def test_a_slack_add_of_a_propose_item_alone_asks_no_attestation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    sent = _slack_server(monkeypatch, 200, {"name": "eng", "backfill_days": 30})
    offer = '{"type": "propose", "include": ["eng-*"]}'
    args = _follow_args(tmp_path, "--members-notified")
    args.item_json = [offer]
    assert cli._cmd_add(args) == 0
    [body] = sent
    assert "members_notified" not in body
    assert body["items"] == [{"type": "propose", "include": ["eng-*"]}]


def test_list_prints_the_reader_options_an_assigned_sources_worker_reported(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Fails when `list` leaves out the options a sitemap worker reported, prints one
    that is not set, prints a nested option other than as its mode and values, or
    prints a line for a source whose worker reported none."""
    options = {
        "sitemap_path": "/sitemap.xml",
        "max_pages": 1000,
        "path_tag_segments": 0,
        "follow_redirects": "same_origin",
        "markdown_alternate": {"mode": "suffix", "suffix": ".md", "root_document": "index.md"},
        "drop_leading_blockquote_prefix": False,
    }
    docs = {"name": "docs", "kind": "mcp", "sync": {}, "reader_options": options}
    assert _list_lines(monkeypatch, capsys, docs) == [
        "docs: reader options: sitemap_path=/sitemap.xml, max_pages=1000, "
        "path_tag_segments=0, follow_redirects=same_origin, "
        "markdown_alternate=suffix (.md, index.md)"
    ]
    noted = {**options, "markdown_alternate": None, "drop_leading_blockquote_prefix": True}
    lines = _list_lines(monkeypatch, capsys, {**docs, "reader_options": noted})
    assert lines[0].endswith("follow_redirects=same_origin, drop_leading_blockquote_prefix=true")
    # Before its first sync, and from an older server, no line; nor for another source.
    for unreported in (
        {**docs, "reader_options": None},
        {"name": "docs", "kind": "mcp", "sync": {}},
    ):
        assert _list_lines(monkeypatch, capsys, unreported) == [""]


def test_list_says_how_long_a_rolling_source_keeps_its_copies(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Fails when `list` leaves out a rolling source's window and its re-derived count,
    says copies are derived again in strict mode, or prints a line for a source whose
    window does not apply yet."""
    since = "2026-12-01T09:00:00+00:00"
    sync = {"rolling_since": since, "rederived_total": 12}
    decks = {"name": "decks", "kind": "gdrive", "sync": sync, "kind_options": {}}
    assert _list_lines(monkeypatch, capsys, decks) == ["decks: 28-day window: 12 copies re-derived"]
    short = {**decks, "kind_options": {"rolling_days": 14}, "sync": {"rolling_since": since}}
    assert _list_lines(monkeypatch, capsys, short) == ["decks: 14-day window: 0 copies re-derived"]
    strict = {**decks, "kind_options": {"rolling_days": 14, "rolling_rederive": False}}
    assert _list_lines(monkeypatch, capsys, strict) == [
        "decks: 14-day window: copies not re-derived"
    ]
    # Media copies handed to transcription again, which no turn writes itself.
    queued = {**decks, "sync": {**sync, "rederive_queued": 3}}
    assert _list_lines(monkeypatch, capsys, queued) == [
        "decks: 28-day window: 12 copies re-derived; 3 handed to transcription again"
    ]
    # Once the governance pass read its copies: the oldest's age and those removed.
    swept = {**sync, "max_derived_age_s": 25 * 86400 + 3600, "purged_unrederived": 3}
    assert _list_lines(monkeypatch, capsys, {**decks, "sync": swept}) == [
        "decks: 28-day window: 12 copies re-derived; oldest copy 25 d; 3 removed unrederived"
    ]
    # Under a day the age is in hours.
    for age, words in ((5 * 3600 + 60, "5 h"), (59 * 60, "<1 h")):
        young = {**sync, "max_derived_age_s": age}
        assert _list_lines(monkeypatch, capsys, {**decks, "sync": young}) == [
            f"decks: 28-day window: 12 copies re-derived; oldest copy {words}"
        ]
    # Below the gate, and from an older server: no line.
    for quiet in ({**decks, "sync": {"rolling_since": ""}}, {**decks, "sync": {}}):
        assert _list_lines(monkeypatch, capsys, quiet) == [""]


def test_list_says_whose_copies_are_being_given_their_cards_tags(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    pending = {"name": "decks", "kind": "gdrive", "sync": {}, "card": {"tags_pending": True}}
    lines = _list_lines(monkeypatch, capsys, pending)
    assert lines == ["decks: tags pending; its copies are being given the card's tags."]
    # Brought to them, not known (a mirrored source) or an older server's answer: none.
    for card in ({"tags_pending": False}, {"tags_pending": None}, {}):
        quiet = {"name": "decks", "kind": "gdrive", "sync": {}, "card": card}
        assert _list_lines(monkeypatch, capsys, quiet) == [""]


def test_list_says_until_when_a_source_is_rate_limited(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    due = (datetime.now(UTC) + timedelta(minutes=12)).replace(microsecond=0)
    sync = {"status": "rate_limited", "paused_until": due.isoformat()}
    lines = _list_lines(monkeypatch, capsys, _slack_source(sync, []))
    assert lines == [f"eng: rate limited; continues at {due.isoformat()}."]
    # Every kind says it, not only Slack.
    other = {"name": "decks", "kind": "gdrive", "sync": dict(sync)}
    lines = _list_lines(monkeypatch, capsys, other)
    assert lines == [f"decks: rate limited; continues at {due.isoformat()}."]
    sync["paused_until"] = "2020-01-01T00:00:00+00:00"  # past: the next pass tries
    assert _list_lines(monkeypatch, capsys, _slack_source(sync, [])) == [""]
    # An older server's answer names a Slack source's next request time in next_due_at.
    older = {"status": "rate_limited", "next_due_at": due.isoformat()}
    assert _list_lines(monkeypatch, capsys, _slack_source(older, [])) == [""]


def test_list_says_what_a_source_s_last_pass_did_to_its_links(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    at = "2026-01-02T00:00:00+00:00"
    sync = {
        "last_synced_at": at,
        "links_written": 3,
        "links_retracted": 0,
        "links_invalid": 0,
        "links_capped": 0,
        "links_refused": {"self_link": 1, "relation_unknown": 0},
    }
    lines = _list_lines(monkeypatch, capsys, {"name": "tickets", "kind": "gdrive", "sync": sync})
    assert lines == [
        f"tickets: links last pass ({at}): 3 written, 0 retracted, 1 refused (self_link 1), "
        "0 invalid, 0 capped"
    ]
    # Nothing counted, or an older server's answer without the fields: no line.
    quiet = {**sync, "links_written": 0, "links_refused": {}}
    for counts in (quiet, {"last_synced_at": at}):
        source = {"name": "tickets", "kind": "gdrive", "sync": counts}
        assert _list_lines(monkeypatch, capsys, source) == [""]


def test_list_says_which_upstream_api_is_turned_off_and_what_an_admin_does(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    action = "Ask an admin of the upstream account to turn the API back on."
    off = {"reason": "accessnotconfigured", "action": action, "at": "2026-03-02T12:00:00+00:00"}
    source = {
        "name": "decks",
        "kind": "gdrive",
        "sync": {"status": "upstream_disabled", "disabled": off},
    }
    _slack_server(monkeypatch, 200, {"sources": [source]})
    argv = ["knowledge", "source", "list", "--namespace", "eng", "--org", "acme"]
    assert cli._cmd_list(_command(argv)) == 0
    out, err = capsys.readouterr()
    assert json.loads(out)["sources"] == [source], "the answer prints as it came"
    assert err.strip() == f"decks: the upstream API is turned off (accessnotconfigured). {action}"
    # Another status, or an older server's answer without `disabled`, names nothing.
    for sync in ({"status": "failed", "disabled": off}, {"status": "upstream_disabled"}):
        quiet = {"name": "decks", "kind": "gdrive", "sync": sync}
        assert _list_lines(monkeypatch, capsys, quiet) == [""]


def test_list_says_what_each_extractor_did_since_its_version_first_ran(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    extractors = [
        {
            "id": "ticket_refs",
            "version": 2,
            "origin": "deployment",
            "matched": 7,
            "linked": 6,
            "dropped": {"capped": 1, "out_of_range": 2},
            "read_in_part": 4,
        },
        {"id": "url_references", "version": 1, "origin": "default", "read_in_part": 1},
        {"id": "commit_references", "version": 1, "origin": "default"},
    ]
    source = {"name": "tickets", "kind": "gdrive", "extractors": extractors}
    assert _list_lines(monkeypatch, capsys, source) == [
        "tickets: extractor deployment/ticket_refs@2: 7 matched, 6 linked, 3 dropped, "
        "4 items read in part since this version first ran",
        "tickets: extractor default/url_references@1: 0 matched, 0 linked, 0 dropped, "
        "1 item read in part since this version first ran",
        "tickets: extractor default/commit_references@1: 0 matched, 0 linked, 0 dropped "
        "since this version first ran",
    ]
    # An older server's answer without the field: no line.
    assert _list_lines(monkeypatch, capsys, {"name": "tickets", "kind": "gdrive"}) == [""]


def test_list_says_when_a_revoked_token_s_copies_are_deleted_and_how_to_stop_it(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    now = datetime.now(UTC).replace(microsecond=0)
    since, purge_at = (now - timedelta(days=2)).isoformat(), (now + timedelta(days=8)).isoformat()
    sync = {"status": "credential_revoked", "revoked_since": since, "revoked_purge_at": purge_at}
    [line] = _list_lines(monkeypatch, capsys, _slack_source(sync, []))
    assert line.startswith(
        f"eng: token refused since {since}; its copies are deleted for good on {purge_at}"
        " unless you run: loom knowledge source rotate --namespace eng --name eng"
    )
    assert line.endswith("--credential-file FILE")
    # A refused token not yet revoked for a day, or an older server's answer, names nothing.
    for shown in (
        {"status": "credential_invalid", "revoked_since": since},
        sync | {"revoked_purge_at": ""},
    ):
        assert _list_lines(monkeypatch, capsys, _slack_source(shown, [])) == [""]


def test_list_says_a_revoked_token_s_copies_are_being_deleted_once_the_time_passed(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    now = datetime.now(UTC).replace(microsecond=0)
    since, purge_at = (now - timedelta(days=11)).isoformat(), (now - timedelta(days=1)).isoformat()
    sync = {"status": "credential_revoked", "revoked_since": since, "revoked_purge_at": purge_at}
    [line] = _list_lines(monkeypatch, capsys, _slack_source(sync, []))
    assert line.startswith(
        f"eng: token refused since {since}; Loom has been deleting its copies since {purge_at};"
        " to read the source again, run: loom knowledge source rotate --namespace eng --name eng"
    )
    assert "unless" not in line and line.endswith("--credential-file FILE")


def test_list_names_each_stopped_channel_with_its_command(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    channels = [
        {"id": "C0000OK01", "name": "general", "status": "ok"},
        {"id": "C0123ABCD", "name": "leadership", "status": "channel_private"},
        {"id": "C0000EXT1", "name": "partners", "status": "channel_external"},
        {"id": "C0000DES1", "name": "design", "status": "not_in_channel"},
        {"id": "C0000GON1", "name": "", "status": "channel_not_found"},
        {"id": "C0000OLD1", "name": "old-proj", "status": "archived"},
    ]
    lines = _list_lines(monkeypatch, capsys, _slack_source({}, channels))
    assert len(lines) == 5
    assert lines[0].startswith(
        "eng: #leadership became private. Loom removes the threads it read from it and "
        "reads it no more. Once it is public, post the notice (the same command without "
        "--members-notified prints it) and run: loom knowledge source update"
    )
    assert lines[1].startswith("eng: #partners is now shared with another organisation.")
    assert lines[2].startswith("eng: The app was removed from #design. Invite it back, then run:")
    assert lines[3].startswith("eng: C0000GON1 was deleted in Slack. Remove it: loom")
    assert lines[4] == "eng: #old-proj is archived; nothing new is read."
    for line, cid in zip(lines[:3], ("C0123ABCD", "C0000EXT1", "C0000DES1"), strict=True):
        again = _command(shlex.split(line.split("run: ")[1])[1:])
        assert (again.name, again.namespace, again.read_again) == ("eng", "eng", [cid])
        assert again.members_notified is True and again.org == "acme"
    remove = _command(shlex.split(lines[3].split("Remove it: ")[1])[1:])
    assert [json.loads(i) for i in remove.remove_item_json] == [
        {"type": "channel", "id": "C0000GON1"}
    ]


PRIVATE_TEXT = "This answer holds text from a private source.\n"


def _slack_add(tmp_path: Path) -> list[str]:
    """A Slack add with no `--members-notified`, as `run_source` takes it."""
    key = tmp_path / "app.txt"
    key.write_text("xoxb-1111111111-2222222222-abc\n", encoding="utf-8")
    add = ["add", "--namespace", "eng docs", "--org", "acme", "--name", "eng", "--kind", "slack"]
    return [*add, "--link", SLACK_LINK, "--credential-file", str(key)]


def test_a_text_form_ends_with_the_answers_notes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Fails when a command that words its answer drops a field the server did not apply
    or a part the answer is missing, prints either ahead of its own lines, or prints
    another standard output or exit code for an answer that carries them."""
    plain = None
    for argv, answer, code in (
        (SYNC_NOW, {"name": "decks", "enabled": True, "starts_after": START}, 0),
        ([*UPDATE, "--pause"], {"name": "handbook", "copies": "kept"}, 0),
        ([*ASSIGN, "--dry-run"], PREVIEWED, 0),
        # The add that wrote nothing: the notice, then the notes.
        (_slack_add(tmp_path), {"notice": NOTICE, "backfill_days": 30}, 2),
    ):
        answer_every_call(monkeypatch, 200, answer)
        assert run_source(argv) == code
        plain = capsys.readouterr()
        answer_every_call(monkeypatch, 200, answer | NOTED)
        assert run_source(argv) == code
        noted = capsys.readouterr()
        assert (noted.out, noted.err) == (plain.out, plain.err + NOTES), argv
    assert plain is not None and plain.err.startswith("Tell each channel's members")


def test_a_form_that_prints_the_answer_adds_no_note(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Fails when a command whose standard output is the answer itself, which holds both
    keys, also prints them as lines, or loses a line it prints beside the JSON."""
    key = tmp_path / "key.json"
    key.write_text("k", encoding="utf-8")
    named = ["--namespace", "docs", "--org", "acme", "--name", "decks"]
    add = ["add", *named, "--kind", "gdrive", "--link", LINK, "--credential-file", str(key)]
    removed = {"name": "decks", "copies": "kept", "mirrored": True}
    for argv, answer in (
        (["list", "--namespace", "docs", "--org", "acme"], {"sources": []}),
        (add, {"name": "decks"}),
        (["update", *named, "--link", LINK], {"name": "decks"}),
        (["remove", *named, "--confirm", "decks"], removed),
        (["exclude", *named, "--id", "source-doc:1:" + "a" * 64], {"excluded": 1}),
        ([*_slack_add(tmp_path), "--dry-run"], {"notice": NOTICE, "backfill_days": 30}),
    ):
        answer_every_call(monkeypatch, 200, answer)
        assert run_source(argv) == 0
        plain = capsys.readouterr()
        answer_every_call(monkeypatch, 200, answer | NOTED)
        assert run_source(argv) == 0
        noted = capsys.readouterr()
        assert json.loads(noted.out) == answer | NOTED, argv
        assert noted.err == plain.err, argv
        if answer is removed:
            assert noted.err == "Stored copies are kept.\n" + PRIVATE_TEXT


def test_the_notes_come_before_the_private_text_line(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Fails when the line about private source text is printed ahead of the notes, or
    is lost to them."""
    answer_every_call(
        monkeypatch, 200, {"name": "decks", "enabled": True, "mirrored": True} | NOTED
    )
    assert run_source(SYNC_NOW) == 0
    assert capsys.readouterr().err == NOTES + PRIVATE_TEXT


def test_the_kind_help_names_every_kind() -> None:
    parser = argparse.ArgumentParser()
    cli.register_knowledge_source_cli(parser.add_subparsers())
    add = parser._subparsers._group_actions[0].choices["source"]  # type: ignore[union-attr]
    text = add._subparsers._group_actions[0].choices["add"].format_help()  # type: ignore[union-attr]
    text = " ".join(text.split())
    assert "The source kind: gdrive, github, linear, notion, recording or slack" in text
    assert "--app-key-file" in text and '{"app_id", "installation_id", "private_key"}' in text


# Fails when the item flags' help does not say where an item's KEY is read.
def test_the_item_flags_help_names_where_a_key_comes_from() -> None:
    parser = argparse.ArgumentParser()
    cli.register_knowledge_source_cli(parser.add_subparsers())
    source = parser._subparsers._group_actions[0].choices["source"]  # type: ignore[union-attr]
    update = source._subparsers._group_actions[0].choices["update"]  # type: ignore[union-attr]
    helps = {a.dest: " ".join((a.help or "").split()) for a in update._actions}
    for dest in ("item_description", "item_tag"):
        assert "`loom sources catalog --source NAME --json`" in helps[dest], dest


# Fails when the `--include` help leaves out a file kind a Drive source's config takes
# (`parse_include`), names the kinds out of their stored order, or names a default other
# than `GDRIVE_DEFAULT_INCLUDE`.
@pytest.mark.parametrize(
    ("command", "then"),
    [
        ("add", "default " + ", ".join(source_domain.GDRIVE_DEFAULT_INCLUDE)),
        ("update", "replacing the stored file kinds"),
    ],
)
def test_the_include_help_names_every_drive_file_kind(command: str, then: str) -> None:
    parser = argparse.ArgumentParser()
    cli.register_knowledge_source_cli(parser.add_subparsers())
    source = parser._subparsers._group_actions[0].choices["source"]  # type: ignore[union-attr]
    text = " ".join(source._subparsers._group_actions[0].choices[command].format_help().split())  # type: ignore[union-attr]
    kinds = ", ".join(source_domain._INCLUDE_KINDS)
    assert f"({kinds}), {then};" in text


def _pending(confirmed_by: str | None = "human:ana@acme.com", **over: Any) -> dict[str, Any]:
    return {
        "id": "pc_31",
        "cause": "retention",
        "deletes_at": "2026-12-13T15:05:00Z",
        "documents": 214,
        "confirmed_by": confirmed_by,
        **over,
    }


def _governed_answer(*changes: dict[str, Any], deferred: dict[str, int] | None = None) -> Any:
    source: dict[str, Any] = {"name": "board calls", "kind": "recording", "sync": {"status": "ok"}}
    source["pending_changes"] = list(changes)
    if deferred is not None:
        source["deferred_deletions"] = deferred
    return {"sources": [source]}


def test_list_prints_each_pending_deletion_with_the_command_that_stops_it(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Fails when an admin's pending change prints no command, or one that names another
    namespace, source, change, org or server than the run read."""
    from tests.unit.cli_commands import parsed

    answer = _governed_answer(_pending(), deferred={"store_deleted": 2, "retention": 1})
    answer_every_call(monkeypatch, 200, answer)
    assert run_source(["list", "--namespace", "team docs", "--org", "acme"]) == 0
    pending, deferred = capsys.readouterr().err.splitlines()
    line, stop = pending.split(" To stop the deletion: ")
    assert line == "board calls: 214 documents will be deleted at 2026-12-13 15:05 UTC (pc_31)."
    again = parsed(stop)
    assert (again.namespace, again.name, again.cancel_pending) == (
        "team docs",
        "board calls",
        "pc_31",
    )
    assert (again.org, again.server) == ("acme", "http://x")
    assert deferred == (
        "board calls: 3 deletions deferred by legal holds (retention passed 1, deleted at Zoom 2)"
    )


@pytest.mark.parametrize(
    "change",
    [_pending(confirmed_by=None), _pending(cause="rule:r_4"), _pending(cause="rule")],
)
def test_a_viewer_s_or_a_rule_s_pending_deletion_prints_no_retention_command(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], change: dict[str, Any]
) -> None:
    answer_every_call(monkeypatch, 200, _governed_answer(change))
    assert run_source(["list", "--namespace", "legal", "--org", "acme"]) == 0
    [line] = capsys.readouterr().err.splitlines()
    assert line == "board calls: 214 documents will be deleted at 2026-12-13 15:05 UTC (pc_31)."


def test_inspect_prints_pending_rows_and_deferred_deletions_in_words(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    [source] = _governed_answer(_pending(), deferred={"store_deleted": 2})["sources"]
    answer_every_call(
        monkeypatch, 200, source | {"retention_days": 30, "retention_unreadable": False}
    )
    assert (
        run_source(["inspect", "--namespace", "legal", "--org", "acme", "--name", "board calls"])
        == 0
    )
    printed = capsys.readouterr()
    out = printed.out.splitlines()
    assert "retention_days: 30" in out and not any("retention_unreadable" in x for x in out)
    assert "deferred_deletions: 2" in out and "  deleted at Zoom\t2" in out
    assert any(x.startswith("pending_changes") for x in out)
    assert "--cancel-pending pc_31" in printed.err


# ------------------------------------------------------------------ a recording source

ADD_ZOOM = ["add", "--namespace", "calls", "--org", "acme", "--name", "weekly"]
ADD_ZOOM += ["--kind", "recording", "--meeting-id", "84512345678"]


def _zoom_key(tmp_path: Path) -> str:
    key = tmp_path / "zoom.json"
    key.write_text('{"account_id": "a", "client_id": "c", "client_secret": "s"}\n')
    return str(key)


def test_a_recording_add_sends_its_meetings_and_the_switch_only_when_given(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    sent = answer_every_call(monkeypatch, 200, {"name": "weekly", "kind": "recording"})
    argv = [*ADD_ZOOM, "--meeting-id", "98765432101", "--credential-file", _zoom_key(tmp_path)]
    assert run_source(argv) == 0
    assert sent == [
        {
            "op": "knowledge.source.add",
            "org": "acme",
            "namespace": "calls",
            "name": "weekly",
            "kind": "recording",
            "credential": '{"account_id": "a", "client_id": "c", "client_secret": "s"}',
            "dry_run": False,
            "config": {"provider": "zoom", "ids": ["84512345678", "98765432101"]},
        }
    ]
    assert run_source([*argv, "--recording-links"]) == 0 and sent[-1]["recording_links"] is True
    assert run_source([*argv, "--no-recording-links"]) == 0 and "recording_links" not in sent[-1]


def test_a_recording_add_takes_no_link_and_needs_a_meeting(
    tmp_path: Path, calls: list[Any], capsys: pytest.CaptureFixture[str]
) -> None:
    key = ["--credential-file", _zoom_key(tmp_path)]
    assert run_source([*ADD_ZOOM, *key, "--link", LINK]) == 2
    assert capsys.readouterr().err.strip() == cli._RECORDING_ITEMS
    bare = ["add", "--namespace", "calls", "--name", "weekly", "--kind", "recording", *key]
    assert run_source(bare) == 2 and "--meeting-id" in capsys.readouterr().err
    drive = ["add", "--namespace", "docs", "--name", "decks", "--kind", "gdrive", *key]
    assert run_source([*drive, "--link", LINK, "--recording-links"]) == 2
    assert run_source([*drive, "--link", LINK, "--meeting-id", "84512345678"]) == 2
    assert capsys.readouterr().err.strip().endswith(cli._MEETING_ID_ALONE)
    assert calls == []


def test_a_recording_add_whose_links_were_not_applied_ends_with_1(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    answer = {"name": "weekly", "kind": "recording", "ignored_args": ["recording_links"]}
    answer_every_call(monkeypatch, 200, answer)
    argv = [*ADD_ZOOM, "--credential-file", _zoom_key(tmp_path), "--recording-links"]
    assert run_source(argv) == 1
    printed = capsys.readouterr()
    assert json.loads(printed.out) == answer
    # The source stands without the links: the line never asks for the add again.
    assert printed.err.splitlines() == [
        "not applied by this server: recording_links; the server stored the source without it",
        cli._LINKS_NOT_ADDED,
    ]
    # Without the flag, the same answer names a field the command did not send.
    assert run_source(argv[:-1]) == 0


def test_an_add_sends_the_retention_keys_given(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    sent = answer_every_call(monkeypatch, 200, {"name": "weekly", "kind": "recording"})
    argv = [*ADD_ZOOM, "--credential-file", _zoom_key(tmp_path)]
    assert run_source(argv) == 0 and "retention" not in sent[-1]
    assert run_source([*argv, "--retention-days", "30"]) == 0
    assert sent[-1]["retention"] == {"retention_days": 30}
    assert run_source([*argv, "--retention-days", "30", "--retention-scope", "all"]) == 0
    assert sent[-1]["retention"] == {"retention_days": 30, "retention_scope": "all"}
    with pytest.raises(SystemExit) as refused:
        run_source([*argv, "--retention-scope", "some"])
    assert refused.value.code == 2


def test_an_add_whose_retention_was_not_applied_ends_with_1(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # A replica a release behind adds the source and drops the retention it does not read.
    answer = {"name": "weekly", "kind": "recording", **UNAPPLIED}
    answer_every_call(monkeypatch, 200, answer)
    argv = [*ADD_ZOOM, "--credential-file", _zoom_key(tmp_path), "--retention-days", "30"]
    assert run_source(argv) == 1
    printed = capsys.readouterr()
    assert json.loads(printed.out) == answer
    assert "try again" not in printed.err
    line, lead, command = printed.err.strip().split("\n")
    assert line == "not applied by this server: retention; the server stored the source without it"
    assert lead == "Set the retention after the upgrade with:"
    # The SDK CLI's command, in the run's namespace and org, with the retention it asked for.
    words = shlex.split(command)
    assert words[:3] == ["loom", "sources", "retention"]
    assert {"--namespace", "calls", "--name", "weekly", "--org", "acme"} <= set(words)
    assert words[words.index("--retention-days") + 1] == "30"
    assert run_source(argv[:-2]) == 0


def test_a_dry_run_whose_retention_was_not_applied_asks_for_the_add_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # A dry run stores nothing: no source stands without the retention, so no remedy follows.
    answer = {"name": "weekly", "kind": "recording", **UNAPPLIED}
    answer_every_call(monkeypatch, 200, answer)
    argv = [*ADD_ZOOM, "--credential-file", _zoom_key(tmp_path), "--retention-days", "30"]
    assert run_source([*argv, "--dry-run"]) == 1
    printed = capsys.readouterr()
    assert json.loads(printed.out) == answer
    assert printed.err.splitlines() == [
        "not applied by this server: retention; try again after the upgrade"
    ]


def test_an_add_that_missed_two_fields_prints_one_line_and_each_remedy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    answer = {
        "name": "weekly",
        "kind": "recording",
        "ignored_args": ["retention", "recording_links"],
    }
    answer_every_call(monkeypatch, 200, answer)
    argv = [*ADD_ZOOM, "--credential-file", _zoom_key(tmp_path), "--recording-links"]
    assert run_source([*argv, "--retention-days", "30"]) == 1
    lines = capsys.readouterr().err.splitlines()
    # In the order the request sent them, each remedy after the one line.
    assert lines[:3] == [
        "not applied by this server: recording_links, retention; the server stored the source "
        "without them",
        cli._LINKS_NOT_ADDED,
        cli._RETENTION_NOT_ADDED,
    ]
    assert shlex.split(lines[3])[:3] == ["loom", "sources", "retention"]
    assert len(lines) == 4


def test_any_field_an_older_server_did_not_apply_ends_with_1(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Fails when a field the command sent outside a fixed list (the mining switch, the
    file kinds) reads as applied, or one it did not send is reported."""
    answer = {"name": "decks", "kind": "gdrive", "ignored_args": ["mine_decisions", "include"]}
    answer_every_call(monkeypatch, 200, answer)
    update = ["update", "--namespace", "docs", "--org", "acme", "--name", "decks"]
    assert run_source([*update, "--no-mining", "--include", "pdf"]) == 1
    printed = capsys.readouterr()
    assert json.loads(printed.out) == answer
    assert printed.err.splitlines() == [
        "not applied by this server: include, mine_decisions; try again after the upgrade"
    ]
    # An add made the source: the line says it stands without the switch, with no retry.
    key = tmp_path / "key.json"
    key.write_text("k", encoding="utf-8")
    add = ["add", "--namespace", "docs", "--org", "acme", "--name", "decks", "--kind", "gdrive"]
    add += ["--link", LINK, "--credential-file", str(key)]
    assert run_source([*add, "--no-mining"]) == 1
    assert capsys.readouterr().err.splitlines() == [
        "not applied by this server: mine_decisions; the server stored the source without it"
    ]
    # Neither command sent a named field here.
    assert run_source(add) == 0 and run_source([*update, "--link", LINK]) == 0
    assert capsys.readouterr().err == ""


def test_a_key_every_body_carries_is_not_reported(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Fails when a key the run did not ask for (an item list sent empty, the add's dry-run
    switch) reads as not applied: a server that stops reading one names it in
    `ignored_args`, and every update and add would then exit 1."""
    ignored = ["add_items", "remove_items", "remove_links", "add_links", "dry_run"]
    answer_every_call(
        monkeypatch, 200, {"name": "decks", "kind": "gdrive", "ignored_args": ignored}
    )
    update = ["update", "--namespace", "docs", "--org", "acme", "--name", "decks"]
    assert run_source([*update, "--link", LINK]) == 1
    assert capsys.readouterr().err.splitlines() == [
        "not applied by this server: add_links; try again after the upgrade"
    ]
    assert run_source([*update, "--no-mining"]) == 0
    key = tmp_path / "key.json"
    key.write_text("k", encoding="utf-8")
    add = ["add", "--namespace", "docs", "--org", "acme", "--name", "decks", "--kind", "gdrive"]
    assert run_source([*add, "--link", LINK, "--credential-file", str(key)]) == 0
    assert capsys.readouterr().err == ""


def test_update_takes_no_recording_links_flag(
    calls: list[Any], capsys: pytest.CaptureFixture[str]
) -> None:
    update = ["update", "--namespace", "calls", "--name", "weekly"]
    for extra in (["--recording-links"], ["--confirm", "weekly"]):
        with pytest.raises(SystemExit) as refused:
            run_source([*update, *extra])
        assert refused.value.code == 2
    assert calls == [] and "unrecognized arguments" in capsys.readouterr().err


def test_rotate_sends_the_name_and_the_credential_read_from_its_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    sent = answer_every_call(
        monkeypatch, 200, {"name": "weekly", "rotated_at": "2026-12-01T00:00:00Z"}
    )
    argv = ["rotate", "--namespace", "calls", "--org", "acme", "--name", "weekly"]
    assert run_source([*argv, "--credential-file", _zoom_key(tmp_path)]) == 0
    assert sent == [
        {
            "op": "knowledge.source.rotate",
            "org": "acme",
            "namespace": "calls",
            "name": "weekly",
            "credential": '{"account_id": "a", "client_id": "c", "client_secret": "s"}',
        }
    ]
    missing = str(tmp_path / "missing.json")
    assert run_source([*argv, "--credential-file", missing]) == 2 and len(sent) == 1


def test_the_server_cli_takes_no_rules_and_exclude_keeps_its_flags() -> None:
    """Exclusion rules are the SDK CLI's (`loom sources rules`); the server CLI's `exclude`
    keeps its restorable form, with no confirm and no let-back-in flag."""
    root = argparse.ArgumentParser()
    cli.register_knowledge_source_cli(root.add_subparsers())
    source = next(
        a
        for a in root._subparsers._group_actions
        if isinstance(a, argparse._SubParsersAction)  # type: ignore[union-attr]
    ).choices["source"]
    commands = next(a for a in source._actions if isinstance(a, argparse._SubParsersAction)).choices
    assert "rules" not in commands
    flags = set(commands["exclude"]._option_string_actions)
    assert {"--name", "--id", "--remove"} <= flags
    assert not {"--confirm", "--let-back-in"} & flags


@pytest.mark.parametrize("flag", ["--optout-reaction", "--confirm"])
def test_update_takes_no_opt_out_reaction_and_no_confirm(
    calls: list[Any], capsys: pytest.CaptureFixture[str], flag: str
) -> None:
    """The opt-out reaction is the SDK CLI's `loom sources optout-reaction`: no command
    sets it from both packages."""
    with pytest.raises(SystemExit) as refused:
        run_source(["update", "--namespace", "eng", "--name", "board", flag, "x"])
    assert refused.value.code == 2 and calls == []
    assert "unrecognized arguments" in capsys.readouterr().err


def test_an_add_with_follow_store_reads_the_source_back(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    following = {"name": "weekly", "kind": "recording", "follow_store": True}
    sent = answer_every_call(monkeypatch, 200, following)
    argv = [*ADD_ZOOM, "--credential-file", _zoom_key(tmp_path)]
    assert run_source([*argv, "--follow-store"]) == 0
    add, inspect = sent[-2:]
    assert add["retention"] == {"follow_store": True}
    assert (inspect["op"], inspect["name"]) == ("knowledge.source.inspect", "weekly")
    assert run_source(argv) == 0 and "retention" not in sent[-1]  # no flag: no read-back
    assert sent[-1]["op"] == "knowledge.source.add"


def test_an_add_whose_follow_store_was_dropped_ends_with_1(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # A replica a release behind drops the nested field without naming it.
    answer_every_call(monkeypatch, 200, {"name": "weekly", "kind": "recording"})
    argv = [*ADD_ZOOM, "--credential-file", _zoom_key(tmp_path), "--follow-store"]
    assert run_source(argv) == 1
    assert capsys.readouterr().err.strip() == cli._FOLLOW_NOT_ADDED
    assert run_source([*argv, "--dry-run"]) == 0  # a dry run stores nothing to read back


def test_inspect_prints_the_switch_and_the_store_check_block(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    check = {"state": "done", "checked": 1030, "total": 1030, "missing_at_store": 412}
    answer = {"name": "weekly", "kind": "recording", "follow_store": False, "store_check": check}
    answer_every_call(monkeypatch, 200, answer)
    assert run_source(["inspect", "--namespace", "calls", "--org", "acme", "--name", "weekly"]) == 0
    out = capsys.readouterr().out.splitlines()
    assert "follow_store: no" in out
    at = out.index("store_check:")
    assert "  state: done" in out[at:] and "  missing_at_store: 412" in out[at:]
    answer_every_call(monkeypatch, 200, {"name": "decks", "kind": "gdrive", "follow_store": False})
    assert run_source(["inspect", "--namespace", "docs", "--org", "acme", "--name", "decks"]) == 0
    assert not any("follow_store" in x for x in capsys.readouterr().out.splitlines())


def _inspect_answers(
    monkeypatch: pytest.MonkeyPatch,
    inspected: dict[str, Any],
    updated: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """`knowledge.source.inspect` answers the fields `inspected` and
    `knowledge.source.update` those of `updated`, else `inspected` again, each beside the
    source's name; what each call sent is returned."""
    sent: list[dict[str, Any]] = []

    def post_op(url: str, op: str, body: dict[str, Any], token: str) -> tuple[int, dict[str, Any]]:
        sent.append({"op": op, **body})
        wrote = op == "knowledge.source.update" and updated is not None
        return 200, {"name": body["name"], **(updated if wrote else inspected)}

    monkeypatch.setattr(cli, "connect", lambda args: ("tok", "flag"))
    monkeypatch.setattr(cli, "refused_for_agent", lambda source: False)
    monkeypatch.setattr(cli, "post_op", post_op)
    return sent


def _updates(sent: list[dict[str, Any]]) -> list[dict[str, Any]]:
    keep = {"op", "org", "namespace", "name"}
    return [
        {k: v for k, v in s.items() if k not in keep}
        for s in sent
        if s["op"] == "knowledge.source.update"
    ]


def test_add_tag_and_remove_tag_change_the_stored_tags(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Fails when an added or removed tag replaces the stored list instead of changing it,
    or when the answer's tags are not printed after the write."""
    sent = _inspect_answers(
        monkeypatch,
        {"card": {"tags": ["team:a", "team:b"]}},
        {"card": {"tags": ["team:a", "team:b", "team:c"]}},
    )
    assert run_source([*UPDATE, "--add-tag", "team:c"]) == 0
    assert run_source([*UPDATE, "--remove-tag", "team:a"]) == 0
    assert _updates(sent) == [{"tags": ["team:a", "team:b", "team:c"]}, {"tags": ["team:b"]}]
    assert [s["op"] for s in sent] == ["knowledge.source.inspect", "knowledge.source.update"] * 2
    assert capsys.readouterr().err.splitlines()[-1] == "tags now: team:a, team:b, team:c"


@pytest.mark.parametrize(
    ("inspected", "why"),
    [
        (
            {"card": None, "degraded": ["knowledge.source.inspect: cards_unread (down)"]},
            "The source's card could not be read; try again.",
        ),
        ({}, "The server that answered keeps no source card."),
    ],
)
def test_add_tag_over_a_card_that_was_not_read_names_why_and_sends_nothing(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    inspected: dict[str, Any],
    why: str,
) -> None:
    """Fails when a card the server could not read is reported as a server that keeps
    none, or when the tags are sent without the stored list."""
    sent = _inspect_answers(monkeypatch, inspected)
    assert run_source([*UPDATE, "--add-tag", "team:c"]) == 1
    assert [s["op"] for s in sent] == ["knowledge.source.inspect"]
    assert capsys.readouterr().err.splitlines()[-1] == why


@pytest.mark.parametrize(
    ("flags", "why"),
    [
        (["--tag", "team:x", "--add-tag", "team:y"], "--tag replaces the list"),
        (["--clear-tags", "--remove-tag", "team:y"], "--clear-tags goes without"),
        (["--description", "Holds the handbook", "--pause"], "card options go alone"),
        (["--description", "Holds the handbook", "--link", LINK], "card options go alone"),
        (["--description", "Holds the handbook", "--item", "file:f1"], "card options go alone"),
        (["--authority", "primary", "--kind-option", "author_tags=true"], "card options go alone"),
        (["--item-description", "nokey"], "--item-description takes KEY=VALUE"),
        (["--example-json", '"open incidents"'], "--example-json: not a JSON object"),
        (["--clear-examples", "--example-json", '{"query": "q"}'], "--clear-examples goes"),
    ],
)
def test_card_options_given_wrong_are_an_argument_error(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    flags: list[str],
    why: str,
) -> None:
    """Fails when a mixed or malformed card option reaches the server."""
    sent = _inspect_answers(monkeypatch, {"card": {"tags": []}})
    assert run_source([*UPDATE, *flags]) == 2
    assert sent == []
    assert why in capsys.readouterr().err


def test_the_card_fields_are_sent_alone_and_as_given(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Fails when a text, a grade, a cleared description or an emptied item is dropped
    or sent in another shape; `--tag` replaces the list without reading it."""
    sent = _inspect_answers(monkeypatch, {"card": {"tags": []}})
    assert run_source([*UPDATE, "--description", "", "--authority", "primary"]) == 0
    assert run_source([*UPDATE, "--tag", "team:a", "--tag", "team:a", "--tag", "lang:en"]) == 0
    assert run_source([*UPDATE, "--clear-tags"]) == 0
    assert run_source([*UPDATE, "--item-description", "channel:C1="]) == 0
    example = {"query": "open incidents", "tags": ["state:open"], "fields": ["severity"]}
    assert run_source([*UPDATE, "--example-json", json.dumps(example)]) == 0
    assert run_source([*UPDATE, "--clear-examples"]) == 0
    assert _updates(sent) == [
        {"description": "", "authority": "primary"},
        {"tags": ["team:a", "lang:en"]},
        {"tags": []},
        {"item_descriptions": {"channel:C1": ""}},
        {"examples": [example]},
        {"examples": []},
    ]
    assert all(s["op"] == "knowledge.source.update" for s in sent)


def test_an_archive_date_is_printed_whether_it_holds_yet_or_not(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Fails when an update that sets a date still ahead prints nothing of it, so the
    person cannot see the archive is stored, or when a cleared one does not say so."""
    ahead = {"status": "current", "archived_on": "2031-03-01", "preferred": ["docs/wiki"]}
    sent = _inspect_answers(
        monkeypatch, {"card": {"tags": []}}, {"card": {"tags": [], "lifecycle": ahead}}
    )
    assert run_source([*UPDATE, "--archived-on", "2031-03-01", "--preferred", "wiki"]) == 0
    assert _updates(sent) == [{"archived_on": "2031-03-01", "preferred_sources": ["wiki"]}]
    err = capsys.readouterr().err.splitlines()
    assert err[-1] == "handbook: archives on 2031-03-01; use docs/wiki"
    held = {**ahead, "status": "archived", "archived_on": "2026-01-31"}
    _inspect_answers(monkeypatch, {"card": {"tags": []}}, {"card": {"tags": [], "lifecycle": held}})
    assert run_source([*UPDATE, "--archived-on", "2026-01-31"]) == 0
    assert capsys.readouterr().err.splitlines()[-1] == (
        "handbook: archived on 2026-01-31; use docs/wiki"
    )
    _inspect_answers(monkeypatch, {"card": {"tags": []}}, {"card": {"tags": [], "lifecycle": None}})
    assert run_source([*UPDATE, "--archived-on", ""]) == 0
    assert capsys.readouterr().err.splitlines()[-1] == "archived: no"


def test_item_tags_replace_an_items_tags_and_print_them(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Fails when two tags of one item are sent apart, or when the tags stored after the
    write are not printed for each item named."""
    stored = {"card": {"tags": [], "item_tags": {"channel:C1": ["team:x"]}}}
    wrote = {"card": {"tags": [], "item_tags": {"channel:C1": ["team:a", "team:b"]}}}
    sent = _inspect_answers(monkeypatch, stored, wrote)
    flags = ["--item-tag", "channel:C1=team:a", "--item-tag", "channel:C1=team:b"]
    assert run_source([*UPDATE, *flags]) == 0
    assert _updates(sent) == [{"item_tags": {"channel:C1": ["team:a", "team:b"]}}]
    assert capsys.readouterr().err.splitlines()[-1] == "item tags now: channel:C1=team:a,team:b"
    sent = _inspect_answers(monkeypatch, stored, {"card": {"tags": [], "item_tags": {}}})
    assert run_source([*UPDATE, "--item-tag", "channel:C1="]) == 0
    assert _updates(sent) == [{"item_tags": {"channel:C1": []}}]
    assert capsys.readouterr().err.splitlines()[-1] == "item tags now: channel:C1=none"


def test_card_advice_hidden_texts_and_a_refusals_findings_are_printed(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Fails when an advisory finding of a saved card, a stored text the saved card hides,
    or a refusing finding of a refused one, is not named to the person who wrote it."""
    hidden = {
        "rule": "loom_word",
        "action": "refuse",
        "field": "item_descriptions.channel:C2",
        "detail": "loom_query",
    }
    advised = {
        "tags": [],
        "card_lint": [
            {"rule": "imperative", "action": "advise", "field": "description", "detail": "do not"},
            hidden,
        ],
    }
    _inspect_answers(monkeypatch, {"card": {"tags": []}}, {"card": advised})
    assert run_source([*UPDATE, "--description", "Do not use for incidents"]) == 0
    err = capsys.readouterr().err.splitlines()
    assert "advice: description: imperative" in err
    assert "hidden: item_descriptions.channel:C2: loom_word loom_query" in err
    finding = {
        "rule": "agent_phrase",
        "action": "refuse",
        "field": "description",
        "detail": "you must",
    }
    refusal = {
        "code": "VALIDATION_FAILED",
        "message": 'description: agent_phrase ("you must")',
        "reason": "description_lint",
        "findings": [finding],
    }
    answer_every_call(monkeypatch, 422, {"detail": refusal})
    assert run_source([*UPDATE, "--description", "You must cite it"]) == 1
    assert capsys.readouterr().err.splitlines()[-1] == "description: agent_phrase you must"


# ---- mail sources ----------------------------------------------------------------------------

ASSIGN_MAIL = ["assign", "--namespace", "docs", "--name", "help", "--worker-subject", "sa:w"]
ASSIGN_MAIL += ["--reader", "pages", "--ref", "help-1", "--generation", "1"]
ASSIGN_MAIL += ["--profile-digest", "ab" * 32, "--selection", "selected", "--item", "inbox"]


class _Terminal:
    """A person at the terminal, who answers every question with `answer`; each question
    asked is kept. Made in the test's body, whose standard output is the one asked whether
    it is a terminal: a fixture's is replaced before the test runs."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.answer = "y"
        self.asked: list[str] = []
        monkeypatch.setattr("sys.stdin.isatty", lambda: True)
        monkeypatch.setattr("sys.stdout.isatty", lambda: True)
        monkeypatch.setattr("builtins.input", self._ask)

    def _ask(self, prompt: str) -> str:
        self.asked.append(prompt)
        return self.answer


def test_assign_sends_the_mail_fields_as_given(
    calls: list[Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fails when a mailbox is sent twice, an attestation's three values are split or
    merged with another's, or a run without a mail flag sends one."""
    _Terminal(monkeypatch)
    assert run_source(ASSIGN_MAIL) == 0
    assert not {"shape", "mailboxes", "mailbox_attestations"} & set(calls[-1][1])
    mail = ["--shape", "email_thread", "--mailbox", "help@example.com"]
    mail += ["--mailbox", "news@example.com", "--mailbox", "help@example.com"]
    mail += ["--attest-mailbox", "help@example.com", "support queue", "support team"]
    mail += ["--attest-mailbox", "news@example.com", "newsletter", "communications"]
    mail += ["--acknowledge-wide-credential"]
    assert run_source([*ASSIGN_MAIL, *mail]) == 0
    sent = calls[-1][1]
    assert sent["shape"] == "email_thread"
    assert sent["mailboxes"] == ["help@example.com", "news@example.com"]
    assert sent["mailbox_attestations"] == [
        {"address": "help@example.com", "purpose": "support queue", "owner": "support team"},
        {"address": "news@example.com", "purpose": "newsletter", "owner": "communications"},
    ]
    assert sent["mailbox_credential_ack"] is True


def test_the_mail_card_options_are_sent_alone(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Fails when a withdrawal or a cleared acknowledgement is not a card run of its own,
    or when the mailboxes an answer names are not printed."""
    _Terminal(monkeypatch)
    shown = {
        "card": {"tags": []},
        "mailboxes": [
            {
                "address": "help@example.com",
                "text": "Reading: attested (support queue)",
                "scope_text": "Credential scope unverified",
            }
        ],
    }
    sent = _inspect_answers(monkeypatch, {"card": {"tags": []}}, shown)
    assert run_source([*UPDATE, "--withdraw-attestation", "news@example.com"]) == 0
    assert run_source([*UPDATE, "--no-acknowledge-wide-credential"]) == 0
    assert run_source([*UPDATE, "--mailbox", "help@example.com", "--description", "The queue"]) == 0
    assert _updates(sent) == [
        {"mailbox_attestations": [{"address": "news@example.com", "withdraw": True}]},
        {"mailbox_credential_ack": False},
        {"description": "The queue", "mailboxes": ["help@example.com"]},
    ]
    err = capsys.readouterr().err.splitlines()
    assert "mailbox help@example.com: Reading: attested (support queue)" in err
    assert "  Credential scope unverified" in err
    assert run_source([*UPDATE, "--no-acknowledge-wide-credential", "--pause"]) == 2


def test_a_refused_mailbox_prints_each_refusal(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Fails when a 422 of the guard prints its first message alone, not the text of each
    refused mailbox."""
    texts = [
        "Mailbox kim@example.com is refused: its address is or was a person's address or alias. "
        "Use a mailbox address no person holds.",
        "Mailbox lee@example.com is refused: the directory reports it as a user mailbox. "
        "Shared, group, list and resource mailboxes can be read.",
    ]
    refusal = {
        "code": "VALIDATION_FAILED",
        "message": texts[0],
        "reason": "personal_mailbox",
        "mailboxes": [
            {"address": "kim@example.com", "rule": "person_address", "text": texts[0]},
            {"address": "lee@example.com", "rule": "user_mailbox", "text": texts[1]},
        ],
    }
    answer_every_call(monkeypatch, 422, {"detail": refusal})
    assert (
        run_source([*UPDATE, "--mailbox", "kim@example.com", "--mailbox", "lee@example.com"]) == 1
    )
    assert capsys.readouterr().err.splitlines()[-2:] == texts
    answer_every_call(monkeypatch, 422, {"detail": refusal})
    assert run_source([*ASSIGN_MAIL, "--org", "acme", "--mailbox", "kim@example.com"]) == 1
    assert capsys.readouterr().err.splitlines()[-2:] == texts


ATTEST = ["--attest-mailbox", "help@example.com", "support queue", "support team"]


@pytest.mark.parametrize(
    "act",
    [ATTEST, ["--withdraw-attestation", "help@example.com"], ["--no-acknowledge-wide-credential"]],
)
def test_a_persons_mail_act_is_sent_only_from_a_persons_terminal(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], act: list[str]
) -> None:
    """Fails when `assign` or `update` sends an attestation, a withdrawal or the
    acknowledgement from a shell without a terminal, which may be an agent's holding the
    person's session, or when a preview or a mailbox list is asked about: the preview
    writes nothing and takes them from anyone."""
    sent = _inspect_answers(monkeypatch, {"card": {"tags": []}})
    assign = [*ASSIGN_MAIL, "--org", "acme", "--shape", "email_thread"]
    assign += ["--mailbox", "help@example.com", *act]
    assert run_source(assign) == 2
    assert run_source([*UPDATE, *act]) == 2
    assert sent == []
    err = capsys.readouterr().err.splitlines()
    assert err[0].startswith("loom knowledge source assign (it sets mailbox_")
    assert err[1].startswith("loom knowledge source update (it sets mailbox_")
    assert all(
        line.endswith("a person must run this in their own terminal; agents: tell the user")
        for line in err
    )
    assert run_source([*assign, "--dry-run"]) == 0
    assert [s["op"] for s in sent] == ["knowledge.source.worker_assign_preview"]
    # A mailbox list alone is no person's act.
    assert run_source([*UPDATE, "--mailbox", "help@example.com"]) == 0
    assert _updates(sent) == [{"mailboxes": ["help@example.com"]}]


def test_a_person_who_says_no_sends_nothing(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Fails when the person at the terminal is not asked, or a no sends the act anyway."""
    terminal = _Terminal(monkeypatch)
    sent = _inspect_answers(monkeypatch, {"card": {"tags": []}})
    terminal.answer = "n"
    assert run_source([*UPDATE, *ATTEST, "--acknowledge-wide-credential"]) == 1
    assert sent == []
    assert terminal.asked == [
        "loom knowledge source update: it sets mailbox_attestations, mailbox_credential_ack. "
        "Send it as you? [y/N] "
    ]
    assert capsys.readouterr().err.splitlines()[-1] == "nothing was changed"
    terminal.answer = "yes"
    assert run_source([*UPDATE, *ATTEST]) == 0
    assert _updates(sent) == [
        {
            "mailbox_attestations": [
                {"address": "help@example.com", "purpose": "support queue", "owner": "support team"}
            ]
        }
    ]


# A token as a sign-in or `loom login` gives one: a JWT whose payload names its org.
SIGNED_IN = "e30." + base64.urlsafe_b64encode(b'{"org":"acme"}').decode().rstrip("=") + ".sig"


@pytest.mark.parametrize("tokenless", [False, True])
@pytest.mark.parametrize(("terminal", "answer"), [(False, ""), (True, "n"), (True, "y")])
def test_a_persons_mail_act_is_asked_about_in_the_words_of_loom_call(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    terminal: bool,
    answer: str,
    tokenless: bool,
) -> None:
    """Fails when `assign` or `update` refuses or asks about a person's act in other words
    than `loom call` (the SDK's `require_terminal`), whose texts they copy, with a token or
    with none as on a single-user server, or ends with another exit code."""
    asked: list[str] = []

    def ask(prompt: str) -> str:
        asked.append(prompt)
        return answer

    monkeypatch.setattr("sys.stdin.isatty", lambda: terminal)
    monkeypatch.setattr("sys.stdout.isatty", lambda: terminal)
    monkeypatch.setattr("builtins.input", ask)
    token = "" if tokenless else SIGNED_IN
    monkeypatch.setattr(cli, "connect", lambda args: (token, "flag" if token else "none"))
    cmd = "loom knowledge source update"
    code = cli._person_refusal(_args(), cmd, {"mailbox_credential_ack": True})
    ours = (code, capsys.readouterr().err, list(asked))
    asked.clear()
    try:
        _person_only.require_terminal(cmd, "it sets mailbox_credential_ack", tokenless=tokenless)
        sdk_code: Any = None
    except SystemExit as e:
        sdk_code = e.code
    assert ours == (sdk_code, capsys.readouterr().err, asked)
    assert (_person_only.SINGLE_USER_TEXT in ours[1]) == (terminal and tokenless)


def test_a_refusal_that_names_no_mailbox_is_printed_after_its_address(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Fails when the credential's refusal, whose text names no mailbox, is printed for each
    refused mailbox without the address it is for: the lines would read as one sentence
    said twice."""
    text = "The credential reaches more than the named mailboxes; scope it to them."
    boxes = ["help@example.com", "news@example.com"]
    refusal = {
        "code": "VALIDATION_FAILED",
        "message": text,
        "reason": "credential_too_wide",
        "mailboxes": [{"address": b, "rule": "credential_too_wide", "text": text} for b in boxes],
    }
    answer_every_call(monkeypatch, 422, {"detail": refusal})
    assert run_source([*UPDATE, "--mailbox", boxes[0], "--mailbox", boxes[1]]) == 1
    assert capsys.readouterr().err.splitlines()[-2:] == [f"{b}: {text}" for b in boxes]


def test_the_attestation_flag_names_its_three_values(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        run_source(["update", "--help"])
    out = " ".join(capsys.readouterr().out.split())
    assert "--attest-mailbox MAILBOX PURPOSE OWNER" in out
    assert "--withdraw-attestation MAILBOX" in out


# ---- --item and --kind-option -------------------------------------------------------------


def test_a_kind_option_is_typed_as_loom_call_types_the_field(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert cli._kind_options(["author_tags=true"]) == {"author_tags": True}
    assert cli._kind_options(["author_tags=false"]) == {"author_tags": False}
    assert cli._kind_options(["author_tags:=true"]) == {"author_tags": True}
    both = cli._kind_options(["author_tags=false", "include_comments=true"])
    assert both == {"author_tags": False, "include_comments": True}
    assert cli._kind_options([]) == {}
    capsys.readouterr()


@pytest.mark.parametrize(
    ("given", "refusal"),
    [
        ("author_tags=yes", "author_tags: expected true or false, got 'yes'"),
        ("author_tags:=tru", "author_tags: not JSON: 'tru'"),
        ("author_tags", "expected KEY=text or KEY:=json, got 'author_tags'"),
        ("=true", "expected KEY=text or KEY:=json, got '=true'"),
        ("include_comments=on", "include_comments: expected true or false, got 'on'"),
        (
            "later_option=1",
            "later_option: not a kind option; known: archived, audience_attested, author_tags, "
            "board_rules, include_comments, private_channels, private_repositories_attested, "
            "private_teams, private_teams_attested, rolling_days, rolling_rederive, "
            "unshare_bound_s",
        ),
        ("rolling_rederive=no", "rolling_rederive: expected true or false, got 'no'"),
        ("rolling_days=ten", "rolling_days: expected a whole number, got 'ten'"),
        (
            "private_teams=members",
            "private_teams takes JSON, not text: write private_teams:=<json>",
        ),
    ],
)
def test_a_kind_option_that_cannot_be_typed_is_refused_before_any_call(
    calls: list[Any], capsys: pytest.CaptureFixture[str], given: str, refusal: str
) -> None:
    assert (
        run_source(["update", "--namespace", "docs", "--name", "decks", "--kind-option", given])
        == 2
    )
    assert calls == []
    assert capsys.readouterr().err == f"--kind-option {refusal}\n"


@pytest.mark.parametrize("given", ["author_tags=yes", "author_tags:=tru"])
def test_a_kind_option_refusal_matches_the_loom_call_refusal(given: str) -> None:
    """Fails when the refusal of a value differs from the one `loom call` gives the
    same field (`sdk/python/loom/cli_fields.py`)."""
    from loom.cli_fields import FieldError, build_body

    key, _, value = given.partition("=")
    with pytest.raises(FieldError) as sdk:
        build_body("knowledge.source.update", [f"kind_options.{key}={value}"])
    with pytest.raises(ValueError) as ours:
        form = cli._option_form(bool | None)
        cli._kind_option_value("author_tags", form, value, key.endswith(":"))
    assert str(sdk.value) == f"kind_options.{ours.value}"


def test_add_and_update_send_their_kind_options(tmp_path: Path, calls: list[Any]) -> None:
    key = tmp_path / "key.json"
    key.write_text("k", encoding="utf-8")
    add = ["add", "--namespace", "docs", "--name", "decks", "--kind", "gdrive", "--link", LINK]
    add += ["--credential-file", str(key), "--kind-option", "author_tags=true"]
    assert run_source(add) == 0 and calls[-1][1]["kind_options"] == {"author_tags": True}
    update = ["update", "--namespace", "docs", "--name", "decks"]
    assert run_source([*update, "--kind-option", "author_tags=false"]) == 0
    assert calls[-1][1]["kind_options"] == {"author_tags": False}
    # Without the flag the body carries no options.
    assert run_source([*update, "--link", LINK]) == 0 and "kind_options" not in calls[-1][1]


def test_an_archived_choice_is_sent_as_its_word_and_the_server_judges_the_word(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Fails when `--kind-option archived=...` is not sent as its text, or when the
    transport's refusal of a word the option does not take is not printed as it answered."""
    update = ["update", "--namespace", "eng", "--org", "acme", "--name", "tracker"]
    sent = answer_every_call(monkeypatch, 200, {"name": "tracker", "kind": "linear"})
    assert run_source([*update, "--kind-option", "archived=retire"]) == 0
    assert sent[-1]["kind_options"] == {"archived": "retire"}
    error = {"loc": ["kind_options", "archived"], "msg": "Input should be 'keep' or 'retire'"}
    refusal = {"code": "VALIDATION_FAILED", "message": "Input validation failed"}
    sent = answer_every_call(monkeypatch, 422, {"detail": refusal | {"errors": [error]}})
    assert run_source([*update, "--kind-option", "archived=later"]) == 1  # a server refusal
    assert sent[-1]["kind_options"] == {"archived": "later"}
    assert (
        capsys.readouterr()
        .err.strip()
        .endswith(
            "HTTP 422 VALIDATION_FAILED: kind_options.archived: Input should be 'keep' or 'retire'"
        )
    )


def test_update_sends_a_rolling_window(calls: list[Any]) -> None:
    """Fails when `--rolling-days` or a rolling `--kind-option` is sent as other than the
    typed option, or the two do not go together. The bound is the server's to check: an
    update names no kind to check it by."""
    update = ["update", "--namespace", "docs", "--name", "decks"]
    assert run_source([*update, "--rolling-days", "28"]) == 0
    assert calls[-1][1]["kind_options"] == {"rolling_days": 28}
    assert run_source([*update, "--kind-option", "rolling_rederive=false"]) == 0
    assert calls[-1][1]["kind_options"] == {"rolling_rederive": False}
    assert run_source([*update, "--kind-option", "rolling_days=10"]) == 0
    assert calls[-1][1]["kind_options"] == {"rolling_days": 10}
    both = [*update, "--kind-option", "rolling_rederive=true", "--rolling-days", "1"]
    assert run_source(both) == 0
    assert calls[-1][1]["kind_options"] == {"rolling_rederive": True, "rolling_days": 1}


def test_a_rolling_window_past_the_bound_prints_the_servers_refusal(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    message = "kind_options.rolling_days: 31 is past this source's 30-day limit"
    refusal = {"code": "BAD_CONFIG", "reason": "kind_options", "message": message}
    answer_every_call(monkeypatch, 422, {"detail": refusal})
    update = ["update", "--namespace", "docs", "--org", "acme", "--name", "decks"]
    assert run_source([*update, "--rolling-days", "31"]) == 1  # a server refusal, as every one
    assert message in capsys.readouterr().err


def test_an_item_is_given_as_type_and_value(tmp_path: Path, calls: list[Any]) -> None:
    key = tmp_path / "key.json"
    key.write_text("k", encoding="utf-8")
    add = ["add", "--namespace", "docs", "--name", "decks", "--kind", "gdrive"]
    add += ["--credential-file", str(key), "--item", "folder:1AbC", "--item", "shared_drives"]
    assert run_source(add) == 0
    assert calls[-1][1]["items"] == [{"type": "folder", "id": "1AbC"}, {"type": "shared_drives"}]
    update = ["update", "--namespace", "docs", "--name", "decks"]
    assert run_source([*update, "--item", "file:f1", "--remove-item", "folder:1AbC"]) == 0
    body = calls[-1][1]
    assert body["add_items"] == [{"type": "file", "id": "f1"}]
    assert body["remove_items"] == [{"type": "folder", "id": "1AbC"}]


def test_a_workspace_s_exclusions_are_given_by_link_or_id(tmp_path: Path, calls: list[Any]) -> None:
    key = tmp_path / "token"
    key.write_text("ntn_integration_token_for_tests", encoding="utf-8")
    rows = "https://www.notion.so/acme/Rows-0123456789abcdef0123456789abcdef?v=1"
    person = "66666666-6666-4666-8666-666666666666"
    add = ["add", "--namespace", "docs", "--name", "wiki", "--kind", "notion"]
    add += ["--credential-file", str(key), "--item", "workspace"]
    assert (
        run_source([*add, "--exclude-data-source", rows, "--item", f"exclude_creator:{person}"])
        == 0
    )
    assert calls[-1][1]["items"] == [
        {"type": "workspace"},
        {"type": "exclude_creator", "id": person},
        {"type": "exclude_data_source", "id": rows},
    ]
    update = ["update", "--namespace", "docs", "--name", "wiki"]
    assert run_source([*update, "--remove-item", f"exclude_data_source:{rows}"]) == 0
    assert calls[-1][1]["remove_items"] == [{"type": "exclude_data_source", "id": rows}]
    assert run_source([*update, "--exclude-data-source", rows]) == 0
    assert calls[-1][1]["add_items"] == [{"type": "exclude_data_source", "id": rows}]
    assert run_source([*update, "--remove-item", f"exclude_creator:{person}"]) == 0
    assert calls[-1][1]["remove_items"] == [{"type": "exclude_creator", "id": person}]


def test_a_page_store_s_workspace_item_takes_no_include_into_it(
    tmp_path: Path, calls: list[Any]
) -> None:
    key = tmp_path / "token"
    key.write_text("ntn_integration_token_for_tests", encoding="utf-8")
    add = ["add", "--namespace", "docs", "--name", "wiki", "--kind", "notion"]
    add += ["--credential-file", str(key), "--item", "workspace", "--include", "docs"]
    assert run_source(add) == 0
    body = calls[-1][1]
    assert (body["items"], body["include"]) == ([{"type": "workspace"}], ["docs"])


def test_a_team_is_given_by_key_or_id_and_its_data_sets_go_into_the_item(
    tmp_path: Path, calls: list[Any]
) -> None:
    key = tmp_path / "key"
    key.write_text("k", encoding="utf-8")
    team_id = "0b6f1a52-3c1e-4a57-9d1b-5f2a9e7c4d10"
    add = ["add", "--namespace", "docs", "--name", "tracker", "--kind", "linear"]
    add += ["--credential-file", str(key), "--item", "team:ENG", "--item", f"team:{team_id}"]
    assert run_source([*add, "--include", "issues,projects", "--include", "documents"]) == 0
    body = calls[-1][1]
    sets = ["issues", "projects", "documents"]
    assert body["items"] == [
        {"type": "team", "key": "ENG", "include": sets},
        {"type": "team", "id": team_id, "include": sets},
    ]
    assert "include" not in body
    update = ["update", "--namespace", "docs", "--name", "tracker", "--item", "workspace"]
    assert run_source([*update, "--include", "issues"]) == 0
    body = calls[-1][1]
    assert body["add_items"] == [{"type": "workspace", "include": ["issues"]}]
    assert "include" not in body


@pytest.mark.parametrize(
    ("given", "refusal"),
    [
        ('{"type": "file", "id": "f1"}', "--item: takes TYPE[:VALUE]; give a JSON item with "),
        (":f1", "--item: expected TYPE[:VALUE], got ':f1'"),
    ],
)
def test_an_item_that_is_not_type_and_value_is_refused_before_any_call(
    calls: list[Any], capsys: pytest.CaptureFixture[str], given: str, refusal: str
) -> None:
    assert run_source(["update", "--namespace", "docs", "--name", "decks", "--item", given]) == 2
    assert calls == [] and capsys.readouterr().err.startswith(refusal)


def test_pause_with_a_kind_option_or_an_item_is_an_argument_error(
    calls: list[Any], capsys: pytest.CaptureFixture[str]
) -> None:
    update = ["update", "--namespace", "docs", "--name", "decks", "--pause"]
    for other in (["--kind-option", "author_tags=true"], ["--item", "file:f1"]):
        assert run_source([*update, *other]) == 2
    assert calls == []
    assert "--pause and --resume are given alone" in capsys.readouterr().err


def test_every_update_flag_that_changes_the_source_is_refused_beside_pause() -> None:
    """Fails when a new `update` flag is left out of `_UPDATE_CHANGES`: `--pause` beside it
    would reach the server and drop the change."""
    parser = argparse.ArgumentParser()
    cli.register_knowledge_source_cli(parser.add_subparsers())
    source = parser._subparsers._group_actions[0].choices["source"]  # type: ignore[union-attr]
    update = source._subparsers._group_actions[0].choices["update"]  # type: ignore[union-attr]
    dests = {a.dest for a in update._actions}
    own = {"namespace", "org", "server_url", "token", "profile", "name", "paused", "help"}
    own |= {"profile_file", "dry_run", "apply", "json", "derivation"}
    assert dests - own == {*cli._UPDATE_CHANGES, *cli._CARD_OPTIONS}


def test_the_command_a_notice_ends_with_keeps_the_items_and_options(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    refusal = {"code": "BAD_CONFIG", "reason": "members_not_notified", "notice": NOTICE}
    _slack_server(monkeypatch, 422, {"detail": refusal | {"message": "members_notified: …"}})
    given = ["--item", "channel:C0123ABCD", "--remove-item", "channel:C0456EFGH"]
    given += ["--kind-option", "author_tags=true"]
    assert cli._cmd_update(_command([*UPDATE_ENG, *given])) == 1
    command = shlex.split(capsys.readouterr().err.strip().split("\n")[-1])
    again = _command(command[1:])
    assert (again.item, again.remove_item) == (["channel:C0123ABCD"], ["channel:C0456EFGH"])
    assert again.kind_option == ["author_tags=true"] and again.members_notified is True


def test_a_kind_option_an_older_server_did_not_apply_ends_with_1(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    answer_every_call(
        monkeypatch, 200, {"name": "decks", "kind": "gdrive", "ignored_args": ["kind_options"]}
    )
    update = ["update", "--namespace", "docs", "--org", "acme", "--name", "decks"]
    assert run_source([*update, "--kind-option", "author_tags=true"]) == 1
    assert capsys.readouterr().err.splitlines() == [
        "not applied by this server: kind_options; try again after the upgrade"
    ]


def test_the_rate_flags_build_the_declared_rate(
    tmp_path: Path, calls: list[Any], capsys: pytest.CaptureFixture[str]
) -> None:
    key = tmp_path / "key.json"
    key.write_text("k", encoding="utf-8")
    add = ["add", "--namespace", "docs", "--name", "decks", "--kind", "gdrive", "--link", LINK]
    add += ["--credential-file", str(key)]
    assert run_source(add) == 0 and "rate_budget" not in calls[-1][1]
    assert run_source([*add, "--declared-rps", "2", "--burst", "4"]) == 0
    assert calls[-1][1]["rate_budget"] == {"declared_rps": 2.0, "burst": 4.0}
    rated = ["--declared-rps", "0.5", "--class-rps", "users.info=1", "--class-rps", "a.b=0.25"]
    assert run_source([*add, *rated]) == 0
    assert calls[-1][1]["rate_budget"] == {
        "declared_rps": 0.5,
        "classes": {"users.info": 1.0, "a.b": 0.25},
    }


RATE_UPDATE = ["update", "--namespace", "docs", "--org", "acme", "--name", "chat"]
STORED_RATE = {"declared_rps": 2.0, "burst": 10.0, "classes": {"users.info": 1.0}}


def _rated(stored: dict[str, Any]) -> dict[str, Any]:
    """The inspect fields of the `stored` declared rate: nulls for what it does not hold,
    as the server answers."""
    return {"rate_budget": {"declared_rps": None, "burst": None, "classes": {}} | stored}


@pytest.mark.parametrize(
    ("flags", "rate"),
    [
        (
            ["--declared-rps", "0.5"],
            {"declared_rps": 0.5, "burst": 10.0, "classes": {"users.info": 1.0}},
        ),
        (
            ["--class-rps", "users.info=0.4", "--class-rps", "a.b=3"],
            {"declared_rps": 2.0, "burst": 10.0, "classes": {"a.b": 3.0, "users.info": 0.4}},
        ),
        (["--burst", "20"], {"declared_rps": 2.0, "burst": 20.0, "classes": {"users.info": 1.0}}),
    ],
)
def test_a_rate_update_changes_only_what_its_flags_name(
    monkeypatch: pytest.MonkeyPatch, flags: list[str], rate: dict[str, Any]
) -> None:
    """Fails when an update sends its flags alone, which the server stores whole, so a
    stored burst, rate or class rate the run does not name is dropped."""
    sent = _inspect_answers(monkeypatch, _rated(STORED_RATE))
    assert run_source([*RATE_UPDATE, *flags]) == 0
    assert [s["op"] for s in sent] == ["knowledge.source.inspect", "knowledge.source.update"]
    assert _updates(sent) == [{"rate_budget": rate}]


def test_no_rate_budget_clears_the_whole_rate_without_reading_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sent = _inspect_answers(monkeypatch, _rated(STORED_RATE))
    assert run_source([*RATE_UPDATE, "--no-rate-budget"]) == 0
    assert run_source([*RATE_UPDATE, "--no-rate-budget", "--pause"]) == 0
    assert [s["op"] for s in sent] == ["knowledge.source.update"] * 2
    assert _updates(sent) == [{"rate_budget": {}}, {"rate_budget": {}, "paused": True}]


@pytest.mark.parametrize(
    ("inspected", "case"),
    [
        ({"kind": "slack"}, "only to a namespace admin"),
        ({"kind": "mcp", "credential_mode": "worker"}, "a source a worker registered"),
        ({"kind": "gdrive", "credential_mode": "crawl"}, "a crawl source"),
    ],
    ids=["not-shown", "worker-registered", "crawl"],
)
def test_a_rate_update_sends_nothing_when_inspect_shows_no_rate(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    inspected: dict[str, Any],
    case: str,
) -> None:
    """Fails when an update sends its flags alone though inspect shows no stored rate,
    which would replace a rate the caller could not read, or when the line it prints
    does not name the case the source is in."""
    sent = _inspect_answers(monkeypatch, inspected)
    assert run_source([*RATE_UPDATE, "--declared-rps", "1", "--resume"]) == 1
    assert [s["op"] for s in sent] == ["knowledge.source.inspect"]
    err = capsys.readouterr().err
    assert err.splitlines()[-1] == cli._RATE_UNREAD and case in err


@pytest.mark.parametrize(
    "value", ["users.info", "=1", "users.info=fast", "users.info=0", "users.info=0.001"]
)
def test_a_bad_class_rate_exits_2_naming_its_form(
    value: str, calls: list[Any], capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as refused:
        run_source(["update", "--namespace", "docs", "--name", "chat", "--class-rps", value])
    assert refused.value.code == 2 and calls == []
    assert "expected CLASS=RPS, for example conversations.history=0.8" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("flag", "value", "said"),
    [
        *(
            ("--declared-rps", v, "requests a second of at least 0.01")
            for v in ("nan", "inf", "0", "-1", "0.000001")
        ),
        *(("--burst", v, "a number of requests, at least 1") for v in ("nan", "inf", "0.5", "x")),
    ],
)
def test_a_rate_that_is_no_finite_positive_number_exits_2_naming_its_flag(
    flag: str, value: str, said: str, calls: list[Any], capsys: pytest.CaptureFixture[str]
) -> None:
    """As --class-rps: `nan` or `inf` never goes out as a JSON number the server refuses."""
    argv = ["update", "--namespace", "docs", "--name", "chat", "--declared-rps", "1"]
    with pytest.raises(SystemExit) as refused:
        run_source([*argv, flag, value])
    assert refused.value.code == 2 and calls == []
    err = capsys.readouterr().err
    assert f"argument {flag}: expected" in err and said in err


@pytest.mark.parametrize(
    ("extra", "said"),
    [
        (["--link", LINK], "rate options go alone, or beside --pause or --resume"),
        (["--no-rate-budget"], "--no-rate-budget goes without --declared-rps"),
    ],
)
def test_a_rate_beside_another_change_is_refused_before_any_call(
    extra: list[str], said: str, calls: list[Any], capsys: pytest.CaptureFixture[str]
) -> None:
    argv = ["update", "--namespace", "docs", "--name", "chat", "--declared-rps", "1", *extra]
    assert run_source(argv) == 2 and calls == []
    assert said in capsys.readouterr().err


def test_a_burst_alone_is_refused_before_any_call(
    tmp_path: Path, calls: list[Any], capsys: pytest.CaptureFixture[str]
) -> None:
    """A burst shapes a declared rate: alone it would limit no request."""
    key = tmp_path / "key.json"
    key.write_text("k", encoding="utf-8")
    add = ["add", "--namespace", "docs", "--name", "decks", "--kind", "gdrive", "--link", LINK]
    assert run_source([*add, "--credential-file", str(key), "--burst", "4"]) == 2 and calls == []
    assert "--burst goes with --declared-rps or --class-rps" in capsys.readouterr().err


def test_a_burst_update_over_no_stored_rate_is_refused_before_the_update(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    sent = _inspect_answers(monkeypatch, _rated({}))
    assert run_source([*RATE_UPDATE, "--burst", "4"]) == 2
    assert [s["op"] for s in sent] == ["knowledge.source.inspect"]
    assert "--burst goes with --declared-rps or --class-rps" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("stored", "flags", "said"),
    [
        ({}, ["--declared-rps", "0.01", "--burst", "3"], "--burst is at most 1 "),
        ({}, ["--declared-rps", "1", "--class-rps", "a.b=0.02", "--burst", "3"], "at most 2 "),
        # A stored class rate the run does not name bounds the burst too.
        ({"classes": {"a.b": 0.5}}, ["--declared-rps", "2", "--burst", "60"], "at most 50 "),
        # So does a stored burst the run keeps.
        (
            {"declared_rps": 2.0, "burst": 150.0},
            ["--declared-rps", "1"],
            "the stored burst of 150 is past 100, the most at the lowest rate declared: "
            "give --burst 100 or less as well",
        ),
        # The cap reads to the millionth it is rounded to, never six digits past it.
        ({}, ["--declared-rps", "1.234567", "--burst", "124"], "--burst is at most 123.4567 "),
    ],
)
def test_a_burst_past_100_seconds_at_the_lowest_rate_is_refused_before_the_update(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    stored: dict[str, Any],
    flags: list[str],
    said: str,
) -> None:
    """Requests sent back to back hold the budget back burst/rate seconds, 100 at most, at
    the lowest rate of the rate the update leaves stored."""
    sent = _inspect_answers(monkeypatch, _rated(stored))
    assert run_source([*RATE_UPDATE, *flags]) == 2 and _updates(sent) == []
    assert said in capsys.readouterr().err


def test_a_burst_at_the_printed_cap_is_sent(monkeypatch: pytest.MonkeyPatch) -> None:
    sent = _inspect_answers(monkeypatch, _rated({}))
    assert run_source([*RATE_UPDATE, "--declared-rps", "0.03", "--burst", "3"]) == 0
    assert run_source([*RATE_UPDATE, "--declared-rps", "1.234567", "--burst", "123.4567"]) == 0
    assert _updates(sent) == [
        {"rate_budget": {"declared_rps": 0.03, "burst": 3.0}},
        {"rate_budget": {"declared_rps": 1.234567, "burst": 123.4567}},
    ]


ZOOM_CREDENTIAL = '{"account_id": "acme-1", "client_id": "app-1", "client_secret": "s-1"}'
PEOPLE = {"provider": "zoom", "scope": "users", "users": ["ana@example.com", "ben@example.com"]}
PEOPLE_NOTICE = "Loom copies the transcripts of the recorded meetings you hold."
ADD_CALLS = ["knowledge", "source", "add", "--namespace", "calls", "--org", "acme"]
ADD_CALLS += ["--name", "team-calls"]
UPDATE_CALLS = ["knowledge", "source", "update", "--namespace", "calls", "--org", "acme"]
UPDATE_CALLS += ["--name", "team-calls"]


def _written(tmp_path: Path, name: str, text: str) -> str:
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    return str(path)


def _recording_argv(tmp_path: Path, config: dict[str, Any] | None = PEOPLE) -> list[str]:
    """An add of a recording source with its credential file, and `config` in a file."""
    argv = [*ADD_CALLS, "--credential-file", _written(tmp_path, "app.json", ZOOM_CREDENTIAL)]
    if config is None:
        return argv
    return [*argv, "--config", _written(tmp_path, "people.json", json.dumps(config))]


def test_a_config_file_adds_a_recording_source_with_the_participants_statement(
    tmp_path: Path, calls: list[Any]
) -> None:
    args = _command([*_recording_argv(tmp_path), "--participants-notified"])
    assert cli._cmd_add(args) == 0
    [(op, body)] = calls
    assert (op, body["kind"], body["dry_run"]) == ("knowledge.source.add", "recording", False)
    assert body["config"] == PEOPLE | {"participants_notified": True}
    assert not {"links", "items", "backfill_days"} & set(body)


@pytest.mark.parametrize(
    "config",
    [{"provider": "zoom", "ids": ["85512345678"]}, None],
    ids=["config-ids", "meeting-id"],
)
def test_a_recording_add_of_meeting_ids_asks_no_statement(
    tmp_path: Path, calls: list[Any], config: dict[str, Any] | None
) -> None:
    argv = _recording_argv(tmp_path, config)
    if config is None:
        argv += ["--kind", "recording", "--meeting-id", "85512345678"]
    assert cli._cmd_add(_command(argv)) == 0
    [(_, body)] = calls
    assert body["config"] == {"provider": "zoom", "ids": ["85512345678"]}
    assert body["dry_run"] is False


def test_a_recording_add_of_named_people_without_the_statement_prints_the_notice(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    sent = _slack_server(monkeypatch, 200, {"notice": PEOPLE_NOTICE, "dry_run": True})
    args = _command([*_recording_argv(tmp_path), "--declared-rps", "2"])
    assert cli._cmd_add(args) == 2
    assert [b["dry_run"] for b in sent] == [True] and sent[0]["config"] == PEOPLE
    printed = capsys.readouterr()
    assert printed.out == ""
    lines = printed.err.strip().split("\n")
    assert lines[0].startswith("Tell the people whose meetings") and PEOPLE_NOTICE in lines
    again = _command(shlex.split(lines[-1])[1:])
    assert (again.participants_notified, again.dry_run, again.kind) == (True, False, "recording")
    assert (again.config, again.credential_file, again.declared_rps) == (
        args.config,
        args.credential_file,
        2.0,
    )


def test_an_asked_recording_dry_run_prints_the_answer_the_notice_and_the_command(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    sent = _slack_server(monkeypatch, 200, {"notice": PEOPLE_NOTICE, "dry_run": True})
    assert cli._cmd_add(_command([*_recording_argv(tmp_path), "--dry-run"])) == 0
    assert sent[0]["dry_run"] is True
    printed = capsys.readouterr()
    assert json.loads(printed.out)["notice"] == PEOPLE_NOTICE
    lines = printed.err.strip().split("\n")
    assert lines[0] == "Give this notice to the people whose meetings this source reads:"
    assert lines[-2] == "Then add the source:" and "--dry-run" not in lines[-1]
    assert shlex.split(lines[-1])[-1] == "--participants-notified"


def test_a_config_read_from_standard_input_is_replayed_as_a_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _slack_server(monkeypatch, 200, {"notice": PEOPLE_NOTICE})
    monkeypatch.setattr(cli, "_json_file", lambda *a: dict(PEOPLE))
    args = _command([*_recording_argv(tmp_path, None), "--config", "-"])
    assert cli._cmd_add(args) == 2
    command = shlex.split(capsys.readouterr().err.strip().split("\n")[-1])
    assert command[command.index("--config") + 1] == "<file>"


@pytest.mark.parametrize(
    ("config", "extra", "said"),
    [
        (None, [], "give --kind"),
        (PEOPLE, ["--meeting-id", "1"], "give --meeting-id or --config, not both"),
        (PEOPLE, ["--backfill-days", "7"], "recording: put backfill_days in the --config file"),
        (PEOPLE, ["--link", LINK], cli._RECORDING_ITEMS),
        (PEOPLE, ["--kind", "slack", "--link", SLACK_LINK], cli._MEETING_ID_ALONE),
        (None, ["--kind", "gdrive", "--link", LINK, "--participants-notified"], "recording only"),
    ],
    ids=["no-kind", "both", "backfill", "link", "slack-config", "statement-elsewhere"],
)
def test_an_add_the_recording_flags_do_not_fit_is_refused_before_any_request(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    config: dict[str, Any] | None,
    extra: list[str],
    said: str,
) -> None:
    sent = _slack_server(monkeypatch, 200, {})
    assert cli._cmd_add(_command([*_recording_argv(tmp_path, config), *extra])) == 2
    assert sent == []
    assert said in capsys.readouterr().err


def test_a_config_and_a_credential_cannot_both_read_standard_input(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    sent = _slack_server(monkeypatch, 200, {})
    args = _command([*ADD_CALLS, "--credential-file", "-", "--config", "-"])
    assert cli._cmd_add(args) == 2 and sent == []
    assert capsys.readouterr().err.strip() == cli._BOTH_STDIN


def test_a_refusal_naming_a_scope_key_says_an_older_build_may_be_running(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    detail = {"code": "BAD_CONFIG", "message": "config: unknown key 'scope'"}
    _slack_server(monkeypatch, 422, {"detail": detail})
    args = _command([*_recording_argv(tmp_path), "--participants-notified"])
    assert cli._cmd_add(args) == 1
    lines = capsys.readouterr().err.strip().split("\n")
    assert "'scope'" in lines[0] and lines[-1] == cli._OLDER_BUILD


def test_a_recording_update_refused_for_its_notice_prints_it_and_the_command(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    refusal = {"code": "BAD_CONFIG", "reason": "notice_required", "notice": PEOPLE_NOTICE}
    sent = _slack_server(monkeypatch, 422, {"detail": refusal | {"message": "notice: …"}})
    config = _written(tmp_path, "people.json", json.dumps(PEOPLE))
    args = _command([*UPDATE_CALLS, "--config", config, "--token", "secret-token"])
    assert cli._cmd_update(args) == 1
    assert sent[0]["config"] == PEOPLE
    lines = capsys.readouterr().err.strip().split("\n")
    assert lines[0].startswith("Tell the people whose meetings") and PEOPLE_NOTICE in lines
    command = shlex.split(lines[-1])
    assert command[-1] == "--participants-notified" and "secret-token" not in lines[-1]
    assert _command(command[1:]).config == config


def test_a_recording_update_sends_the_statement_inside_its_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    sent = _slack_server(monkeypatch, 200, {"name": "team-calls"})
    config = _written(tmp_path, "people.json", json.dumps(PEOPLE))
    args = _command([*UPDATE_CALLS, "--config", config, "--participants-notified"])
    assert cli._cmd_update(args) == 0
    assert sent[0]["config"] == PEOPLE | {"participants_notified": True}
    assert "participants_notified" not in sent[0]
    # The statement alone says nothing about a config.
    assert cli._cmd_update(_command([*UPDATE_CALLS, "--participants-notified"])) == 2
    assert len(sent) == 1
    assert "--participants-notified goes with --config" in capsys.readouterr().err


# ---- a github source's App credential and attestation --------------------------------------

_GITHUB_ADD = ["knowledge", "source", "add", "--namespace", "eng", "--org", "acme"]
_GITHUB_ADD += ["--name", "issues", "--kind", "github", "--item", "repository:acme/api"]
_ROTATE = ["knowledge", "source", "rotate", "--namespace", "eng", "--org", "acme"]
_ROTATE += ["--name", "issues"]
_UPDATE = ["knowledge", "source", "update", "--namespace", "eng", "--org", "acme"]
_UPDATE += ["--name", "issues"]


def _app_key(tmp_path: Path) -> Path:
    key = tmp_path / "app.pem"
    key.write_text("example-app-key\nline two\n", "utf-8")
    return key


def test_the_app_flags_make_the_credential_on_add_and_on_rotate(
    tmp_path: Path, calls: list[Any]
) -> None:
    key = _app_key(tmp_path)
    app = ["--app-id", "Iv23liAbc", "--installation-id", "7", "--app-key-file", str(key)]
    assert cli._cmd_add(_command([*_GITHUB_ADD, *app])) == 0
    assert cli._cmd_rotate(_command([*_ROTATE, *app])) == 0
    want = {
        "app_id": "Iv23liAbc",
        "installation_id": 7,
        "private_key": "example-app-key\nline two",
    }
    [(op_add, added), (op_rotate, rotated)] = calls
    assert (op_add, op_rotate) == ("knowledge.source.add", "knowledge.source.rotate")
    assert json.loads(added["credential"]) == json.loads(rotated["credential"]) == want
    assert added["items"] == [{"type": "repository", "id": "acme/api"}]


@pytest.mark.parametrize("command", [_GITHUB_ADD, _ROTATE])
def test_a_credential_file_or_an_app_key_file_and_never_both(
    command: list[str], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    key = str(_app_key(tmp_path))
    for extra in ([], ["--credential-file", key, "--app-key-file", key]):
        with pytest.raises(SystemExit) as e:
            _command([*command, *extra])
        assert e.value.code == 2
        assert "--credential-file" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("flags", "said"),
    [
        (["--credential-file", "KEY", "--app-id", "1"], "go with --app-key-file"),
        (["--credential-file", "KEY", "--installation-id", "7"], "go with --app-key-file"),
        (["--app-key-file", "KEY"], "give --app-id and --installation-id"),
        (["--app-key-file", "KEY", "--app-id", "1"], "give --app-id and --installation-id"),
    ],
)
def test_the_app_flags_go_only_together(
    flags: list[str],
    said: str,
    tmp_path: Path,
    calls: list[Any],
    capsys: pytest.CaptureFixture[str],
) -> None:
    key = str(_app_key(tmp_path))
    flags = [key if f == "KEY" else f for f in flags]
    assert cli._cmd_add(_command([*_GITHUB_ADD, *flags])) == 2
    assert cli._cmd_rotate(_command([*_ROTATE, *flags])) == 2
    assert said in capsys.readouterr().err and calls == []


def test_an_installation_id_that_is_not_a_number_is_refused(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    app = ["--app-id", "1", "--installation-id", "seven", "--app-key-file", str(_app_key(tmp_path))]
    with pytest.raises(SystemExit) as e:
        _command([*_GITHUB_ADD, *app])
    assert e.value.code == 2 and "--installation-id" in capsys.readouterr().err


def test_the_add_command_printed_again_keeps_the_app_flags(tmp_path: Path) -> None:
    key = str(_app_key(tmp_path))
    app = ["--app-id", "Iv23liAbc", "--installation-id", "7", "--app-key-file", key]
    args = _command([*_GITHUB_ADD, *app, "--private-repositories-attested"])
    flags, _ = cli._replayed_flags(args, {})
    again = _command(["knowledge", "source", "add", "--namespace", "eng", *flags])
    assert (again.app_id, again.installation_id, again.app_key_file) == ("Iv23liAbc", 7, key)
    assert again.credential_file is None and again.private_repositories_attested is True


def test_the_github_attestation_is_sent_as_a_kind_option(tmp_path: Path, calls: list[Any]) -> None:
    key = str(_app_key(tmp_path))
    app = ["--app-id", "1", "--installation-id", "7", "--app-key-file", key]
    assert cli._cmd_add(_command([*_GITHUB_ADD, *app, "--private-repositories-attested"])) == 0
    assert cli._cmd_update(_command([*_UPDATE, "--private-repositories-attested"])) == 0
    [(_, added), (_, updated)] = calls
    assert added["kind_options"] == {"private_repositories_attested": True}
    assert updated["kind_options"] == {"private_repositories_attested": True}
    calls.clear()
    assert cli._cmd_update(_command([*_UPDATE, "--item", "repository:acme/web"])) == 0
    assert "kind_options" not in calls[0][1]


def test_an_update_adds_and_removes_a_repository_by_its_name(calls: list[Any]) -> None:
    assert cli._cmd_update(_command([*_UPDATE, "--item", "repository:acme/web"])) == 0
    assert cli._cmd_update(_command([*_UPDATE, "--remove-item", "repository:acme/web"])) == 0
    [(_, added), (_, removed)] = calls
    assert added["add_items"] == [{"type": "repository", "id": "acme/web"}]
    assert removed["remove_items"] == [{"type": "repository", "id": "acme/web"}]


PROFILE = {"links": [{"id": "fixed_by", "field": "fixed_by", "relation": "fixed_by"}]}
PREVIEW = {
    "sampled": 1,
    "items": [
        {
            "source_uri": "linear://acme/ENG-1",
            "title": "Crash on save",
            "added": [
                {
                    "relation": "fixed_by",
                    "from": "linear://acme/ENG-1",
                    "to": "linear://acme/ENG-2",
                    "authority": "lead",
                    "asserter": "fixed_by",
                }
            ],
            "changed": [
                {
                    "relation": "fixes",
                    "from": "linear://acme/ENG-3",
                    "to": "linear://acme/ENG-1",
                    "authority": "strong",
                    "authority_rule": "own",
                    "asserter": "field:fixes",
                }
            ],
            "removed": [],
            "unchanged": 0,
        }
    ],
    "totals": {"added": 1, "changed": 1, "items_changed": 1},
    "rules": {"links": {"added": ["fixed_by"], "removed": [], "changed": []}},
    "truncated": False,
}
APPLIED = {"profile_version": 2, "digest": "links=0123456789abcdef", "changed": True}


def _profile_file(tmp_path: Path, value: object = PROFILE) -> str:
    path = tmp_path / "profile.json"
    path.write_text(json.dumps(value), encoding="utf-8")
    return str(path)


def test_a_profile_file_is_previewed_unless_apply_is_given(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Fails when a run without `--apply` writes, when the preview drops the hint that
    nothing was written, or when an applied run sends `dry_run`."""
    path = _profile_file(tmp_path)
    sent = answer_every_call(monkeypatch, 200, {"name": "handbook", "preview": PREVIEW})
    assert run_source([*UPDATE, "--profile-file", path]) == 0
    out, err = capsys.readouterr()
    assert out.splitlines() == [
        "Previewed 1 item",
        "  links added: fixed_by",
        "  totals: added 1, changed 1, items_changed 1",
        "  linear://acme/ENG-1: 0 unchanged",
        "    + fixed_by linear://acme/ENG-1 -> linear://acme/ENG-2 (lead, fixed_by)",
        "    ~ fixes linear://acme/ENG-3 -> linear://acme/ENG-1 (strong, field:fixes)",
    ]
    assert err.strip() == cli.PROFILE_APPLY_HINT
    assert run_source([*UPDATE, "--profile-file", path, "--dry-run"]) == 0
    capsys.readouterr()
    sent_apply = answer_every_call(monkeypatch, 200, {"name": "handbook", "profile": APPLIED})
    assert run_source([*UPDATE, "--profile-file", path, "--apply"]) == 0
    out, err = capsys.readouterr()
    assert out.strip() == "profile: version 2, digest links=0123456789abcdef, changed true"
    assert err == ""
    call = {"op": "knowledge.source.update", "org": "acme", "namespace": "docs"}
    previewed = {**call, "name": "handbook", "profile": PROFILE, "dry_run": True}
    assert sent == [previewed, previewed]
    assert sent_apply == [{**call, "name": "handbook", "profile": PROFILE}]


def test_a_profile_file_beside_the_login_profile_signs_with_it_and_sends_the_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Fails when `--profile-file` and `--profile`, the login profile, overwrite each other:
    the run signs in with the named login and sends the file's profile."""
    path = _profile_file(tmp_path)
    sent = answer_every_call(monkeypatch, 200, {"name": "handbook", "profile": APPLIED})
    signed: list[str | None] = []

    def connect(args: argparse.Namespace) -> tuple[str, str]:
        signed.append(args.profile)
        return "tok", "flag"

    monkeypatch.setattr(cli, "connect", connect)
    assert run_source([*UPDATE, "--profile-file", path, "--profile", "work", "--apply"]) == 0
    assert signed == ["work"]
    call = {"op": "knowledge.source.update", "org": "acme", "namespace": "docs"}
    assert sent == [{**call, "name": "handbook", "profile": PROFILE}]
    assert capsys.readouterr().err == ""


def test_a_preview_prints_each_items_extractor_matches_on_one_line(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Fails when a match's text breaks its line, or when the matches past those listed
    are not counted."""
    match = {
        "extractor": "deployment/ticket_refs@1",
        "field": "body",
        "span": [4, 10],
        "text": "ENG-12",
        "before": "See ",
        "after": " now",
        "address": "https://tracker.example.com/ENG/12",
        "outcome": "accepted",
    }
    dropped = {**match, "span": [20, 26], "text": "OPS\n99", "address": "", "outcome": "invalid"}
    item = {
        "source_uri": "linear://acme/ENG-1",
        "unchanged": 0,
        "matches": [match, dropped],
        "matches_total": 5,
    }
    preview = {"sampled": 1, "items": [item], "totals": {}, "rules": {}, "truncated": False}
    answer_every_call(monkeypatch, 200, {"name": "handbook", "preview": preview})
    assert run_source([*UPDATE, "--profile-file", _profile_file(tmp_path)]) == 0
    assert capsys.readouterr().out.splitlines()[2:] == [
        '    * deployment/ticket_refs@1 4-10 "ENG-12" -> https://tracker.example.com/ENG/12 '
        "accepted",
        '    * deployment/ticket_refs@1 20-26 "OPS\\n99" -> - invalid',
        "    3 more matches",
    ]


def test_a_preview_prints_each_items_keys_and_counts_the_rest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Fails when a key line drops its kind or span, or when the keys past those listed
    are not counted."""
    key = {"kind": "error_code", "value": "62", "span": [12, 20]}
    item = {"source_uri": "linear://acme/ENG-1", "unchanged": 0, "keys": [key], "keys_total": 3}
    preview = {"sampled": 1, "items": [item], "totals": {}, "rules": {}, "truncated": True}
    answer_every_call(monkeypatch, 200, {"name": "handbook", "preview": preview})
    assert run_source([*UPDATE, "--profile-file", _profile_file(tmp_path)]) == 0
    assert capsys.readouterr().out.splitlines()[2:] == [
        "    key error_code:62 12-20",
        "    2 more keys",
        "  more items, links, facets, keys, strips or blocks than listed",
    ]


def test_a_preview_prints_each_items_strips_blocks_and_refetch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Fails when a strip's excerpt breaks its line, when an untrusted valid block reads
    as counted, or when an item only a fetch makes whole is not said."""
    strip = {"rule": "footer", "start": 40, "end": 62, "chars": 22, "excerpt": "-- sent\nby"}
    blocks = [
        {"block": "verdict", "author": "bo@example.com", "state": "valid", "trusted": False},
        {"block": "verdict", "author": "", "state": "invalid", "reason": "block_invalid_enum"},
    ]
    item = {
        "source_uri": "linear://acme/ENG-1",
        "unchanged": 0,
        "stripped": [strip],
        "blocks": blocks,
        "refetch": True,
    }
    preview = {"sampled": 1, "items": [item], "totals": {}, "rules": {}, "truncated": False}
    answer_every_call(monkeypatch, 200, {"name": "handbook", "preview": preview})
    assert run_source([*UPDATE, "--profile-file", _profile_file(tmp_path)]) == 0
    assert capsys.readouterr().out.splitlines()[2:] == [
        "    strip footer 40-62 '-- sent\\nby'",
        "    block verdict by bo@example.com: untrusted",
        "    block verdict by ?: block_invalid_enum",
        "    refetch: a changed strip rule left text only a fetch restores",
    ]


def test_a_preview_prints_each_items_facets_and_their_drops(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Fails when a facet line loses its sign or rule, when a facet drop is folded into the
    plain dropped line, or when a value breaks its line."""
    facet = {"field": "component", "type": "enum", "rule_id": "component"}
    item = {
        "source_uri": "linear://acme/ENG-1",
        "unchanged": 0,
        "facets": [
            {**facet, "value": "A", "change": "added"},
            {**facet, "value": "B", "change": "removed"},
            {**facet, "field": "owner", "value": "x\ny", "rule_id": "owner", "change": "unchanged"},
        ],
        "dropped": {"cap": 1, "facet:component:enum_unknown": 2, "facet:due:empty": 1},
    }
    preview = {"sampled": 1, "items": [item], "totals": {}, "rules": {}, "truncated": False}
    answer_every_call(monkeypatch, 200, {"name": "handbook", "preview": preview})
    assert run_source([*UPDATE, "--profile-file", _profile_file(tmp_path)]) == 0
    assert capsys.readouterr().out.splitlines()[2:] == [
        "    + facet component=A  (component)",
        "    - facet component=B  (component)",
        "      facet owner=x y  (owner)",
        "    dropped: cap 1",
        "    dropped component: enum_unknown 2",
        "    dropped due: empty 1",
    ]


def test_a_profile_answer_prints_as_json_with_json(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    answer = {"name": "handbook", "preview": PREVIEW}
    answer_every_call(monkeypatch, 200, answer)
    assert run_source([*UPDATE, "--profile-file", _profile_file(tmp_path), "--json"]) == 0
    out, err = capsys.readouterr()
    assert json.loads(out) == answer and err.strip() == cli.PROFILE_APPLY_HINT


@pytest.mark.parametrize(
    ("flags", "line"),
    [
        (["--dry-run"], "--dry-run goes with --profile-file"),
        (["--apply"], "--apply goes with --profile-file"),
        (["--pause", "--json"], "--json goes with --profile-file"),
        (["--profile-file", "{p}", "--link", LINK], "run it without --link"),
        (["--profile-file", "{p}", "--pause"], "run it without --pause"),
        (["--profile-file", "{p}", "--description", "x"], "run it without --description"),
    ],
)
def test_a_profile_flag_out_of_place_sends_nothing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    flags: list[str],
    line: str,
) -> None:
    """The server changes a profile on its own, so a run that names another change, or
    a preview switch without a file, is refused before any call."""
    sent = answer_every_call(monkeypatch, 200, {"name": "handbook"})
    path = _profile_file(tmp_path)
    assert run_source([*UPDATE, *(f.replace("{p}", path) for f in flags)]) == 2
    assert sent == [] and line in capsys.readouterr().err


def test_dry_run_and_apply_together_are_an_argument_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sent = answer_every_call(monkeypatch, 200, {"name": "handbook"})
    with pytest.raises(SystemExit) as refused:
        run_source([*UPDATE, "--profile-file", _profile_file(tmp_path), "--dry-run", "--apply"])
    assert refused.value.code == 2 and sent == []


def test_a_profile_file_that_is_not_an_object_sends_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    sent = answer_every_call(monkeypatch, 200, {"name": "handbook"})
    assert run_source([*UPDATE, "--profile-file", _profile_file(tmp_path, [PROFILE])]) == 2
    assert sent == [] and "expected a JSON object" in capsys.readouterr().err


def test_a_server_that_ignores_the_profile_exits_1_with_no_hint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """An older server answers 200 and names the profile in `ignored_args`: nothing was
    previewed or applied, so the run fails and says so instead of printing the hint."""
    answer_every_call(
        monkeypatch, 200, {"name": "handbook", "ignored_args": ["profile", "dry_run"]}
    )
    assert run_source([*UPDATE, "--profile-file", _profile_file(tmp_path)]) == 1
    out, err = capsys.readouterr()
    assert out == "" and "profile, dry_run" in err and cli.PROFILE_APPLY_HINT not in err


def test_a_profile_key_the_server_does_not_know_is_named(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    refusal = {
        "detail": {
            "code": "VALIDATION_FAILED",
            "message": "Input validation failed",
            "errors": [
                {
                    "type": "extra_forbidden",
                    "loc": ["profile", "person_edges"],
                    "msg": "Extra inputs are not permitted",
                }
            ],
        }
    }
    answer_every_call(monkeypatch, 422, refusal)
    path = _profile_file(tmp_path, {"person_edges": True})
    assert run_source([*UPDATE, "--profile-file", path, "--apply"]) == 1
    assert capsys.readouterr().err.strip() == (
        "this server does not run profile.person_edges yet; try again after the upgrade"
    )


def test_add_sends_the_profile_and_names_the_update_when_it_was_not_stored(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """An older server stores the source without the profile: the run fails and names
    the update that sets it after the upgrade."""
    key = tmp_path / "key.json"
    key.write_text("k", encoding="utf-8")
    sent = answer_every_call(monkeypatch, 200, {"name": "decks", "ignored_args": ["profile"]})
    add = ["add", "--namespace", "docs", "--name", "decks", "--kind", "gdrive", "--link", LINK]
    add += ["--org", "acme", "--credential-file", str(key)]
    path = _profile_file(tmp_path)
    add += ["--profile-file", path]
    assert run_source(add) == 1
    assert sent[0]["profile"] == PROFILE
    assert capsys.readouterr().err.splitlines()[-2:] == [
        "Set the profile after the upgrade with:",
        "  loom knowledge source update --server-url http://x --org acme --namespace docs "
        f"--name decks --profile-file {path} --apply",
    ]


@pytest.mark.parametrize(("status", "code"), [(403, "FORBIDDEN"), (422, "VALIDATION_FAILED")])
def test_add_with_a_profile_refused_prints_the_refusal_and_exits_1(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    status: int,
    code: str,
) -> None:
    """Fails when a refused add with a profile exits 0, prints a profile hint, or drops
    the refusal's line."""
    key = tmp_path / "key.json"
    key.write_text("k", encoding="utf-8")
    answer_every_call(monkeypatch, status, {"detail": {"code": code, "message": "refused"}})
    add = ["add", "--namespace", "docs", "--name", "decks", "--kind", "gdrive", "--link", LINK]
    add += ["--org", "acme", "--credential-file", str(key)]
    add += ["--profile-file", _profile_file(tmp_path)]
    assert run_source(add) == 1
    out, err = capsys.readouterr()
    assert out == ""
    assert err.splitlines() == [f"knowledge.source.add → HTTP {status} {code}: refused"]


def test_add_reading_the_profile_from_stdin_names_the_update_with_a_file_placeholder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Fails when the update printed after a profile read from standard input names `-`,
    which a replayed command would wait on with nothing to read."""
    key = tmp_path / "key.json"
    key.write_text("k", encoding="utf-8")
    sent = answer_every_call(monkeypatch, 200, {"name": "decks", "ignored_args": ["profile"]})
    monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps(PROFILE)))
    add = ["add", "--namespace", "docs", "--name", "decks", "--kind", "gdrive", "--link", LINK]
    add += ["--org", "acme", "--credential-file", str(key), "--profile-file", "-"]
    assert run_source(add) == 1
    assert sent[0]["profile"] == PROFILE
    assert capsys.readouterr().err.splitlines()[-1] == (
        "  loom knowledge source update --server-url http://x --org acme --namespace docs "
        "--name decks --profile-file '<file>' --apply"
    )


def test_add_names_the_update_when_the_stored_source_lacks_its_profile(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A server that stored the source but not its profile answers without `profile`:
    the run fails and names the update that sets it, and a dry run, which stores
    nothing, does not."""
    key = tmp_path / "key.json"
    key.write_text("k", encoding="utf-8")
    noted = ["knowledge.source.add: profile_not_stored (OVERLOADED: the lease is held)"]
    answer_every_call(monkeypatch, 200, {"name": "decks", "degraded": noted})
    path = _profile_file(tmp_path)
    add = ["add", "--namespace", "docs", "--name", "decks", "--kind", "gdrive", "--link", LINK]
    add += ["--org", "acme", "--credential-file", str(key), "--profile-file", path]
    assert run_source(add) == 1
    assert capsys.readouterr().err.splitlines() == [
        "The source was added without its profile; the answer's degraded says why. Set it with:",
        "  loom knowledge source update --server-url http://x --org acme --namespace docs "
        f"--name decks --profile-file {path} --apply",
    ]
    assert run_source([*add, "--dry-run"]) == 0
    assert capsys.readouterr().err == ""


# ---- the re-derivation after a profile change ----


def test_list_notes_a_derivation_that_is_not_current(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Fails when a lap's progress or its unprocessed items leave the notes, when a
    current source gets a line, or when the answer's JSON is not printed."""
    lap = {"state": "backfill", "profile_version": 3, "done": 1200, "total": 5000}
    sources = [
        {"name": "tickets", "kind": "linear", "derivation": lap},
        {"name": "wiki", "kind": "web", "derivation": {"state": "current", "profile_version": 3}},
        {"name": "runbooks", "kind": "web", "derivation": {**lap, "unprocessed": {"too_large": 2}}},
        {"name": "specs", "kind": "web", "derivation": {**lap, "state": "cancelled"}},
        {
            "name": "shared",
            "kind": "gdrive",
            "derivation": {"state": "catch_up", "profile_version": 1},
        },
    ]
    _slack_server(monkeypatch, 200, {"sources": sources})
    argv = ["knowledge", "source", "list", "--namespace", "eng", "--org", "acme"]
    assert cli._cmd_list(_command(argv)) == 0
    out, err = capsys.readouterr()
    assert json.loads(out)["sources"] == sources
    assert err.strip().split("\n") == [
        "tickets: derivation backfill v3, 1,200 / 5,000",
        "runbooks: derivation backfill v3, 1,200 / 5,000, unprocessed: too_large 2",
        "specs: derivation cancelled at 1,200 / 5,000: the backfill stops; items the sync "
        "reads again still re-derive",
        "shared: derivation catch_up v1",
    ]


def test_derivation_cancel_sends_the_name_and_the_action_alone(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    answer = {
        "name": "handbook",
        "derivation": {"state": "cancelled", "profile_version": 3, "done": 1200, "total": 5000},
    }
    sent = answer_every_call(monkeypatch, 200, answer)
    assert run_source([*UPDATE, "--derivation", "cancel"]) == 0
    call = {"op": "knowledge.source.update", "org": "acme", "namespace": "docs"}
    assert sent == [{**call, "name": "handbook", "derivation": "cancel"}]
    assert capsys.readouterr().out.strip() == (
        "handbook: derivation cancelled at 1,200 / 5,000: the backfill stops; items the "
        "sync reads again still re-derive"
    )


def test_update_help_tells_derivation_resume_from_resume(
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit):
        run_source(["update", "--help"])
    help_text = " ".join(capsys.readouterr().out.split())
    assert "--derivation {cancel,resume}" in help_text
    assert "(not --resume, which resumes a paused source)" in help_text


@pytest.mark.parametrize(
    ("flags", "line"),
    [
        (["--profile-file", "{p}"], "--derivation is given alone: run it without --profile-file"),
        (["--pause"], "--derivation is given alone: run it without --pause"),
        (["--link", LINK], "--derivation is given alone: run it without --link"),
        (["--description", "x"], "--derivation is given alone: run it without --description"),
    ],
)
def test_derivation_beside_another_change_sends_nothing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    flags: list[str],
    line: str,
) -> None:
    sent = answer_every_call(monkeypatch, 200, {"name": "handbook"})
    path = _profile_file(tmp_path)
    argv = [*UPDATE, "--derivation", "cancel", *(f.replace("{p}", path) for f in flags)]
    assert run_source(argv) == 2
    assert sent == [] and line in capsys.readouterr().err


def test_a_server_that_ignores_derivation_exits_1(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    answer_every_call(monkeypatch, 200, {"name": "handbook", "ignored_args": ["derivation"]})
    assert run_source([*UPDATE, "--derivation", "resume"]) == 1
    out, err = capsys.readouterr()
    assert out == "" and "derivation" in err


def test_a_preview_prints_its_backfill_and_an_apply_the_lap_it_starts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    preview = {**PREVIEW, "backfill": {"items": 1200, "classes": ["links"]}}
    answer_every_call(monkeypatch, 200, {"name": "handbook", "preview": preview})
    assert run_source([*UPDATE, "--profile-file", _profile_file(tmp_path)]) == 0
    assert capsys.readouterr().out.splitlines()[-1] == "backfill: 1,200 items"
    # 0 where the source's counts are not shown, as for a mirrored source: no line
    hidden = {**PREVIEW, "backfill": {"items": 0, "classes": ["links"]}}
    answer_every_call(monkeypatch, 200, {"name": "handbook", "preview": hidden})
    assert run_source([*UPDATE, "--profile-file", _profile_file(tmp_path)]) == 0
    assert "backfill:" not in capsys.readouterr().out
    derivation = {"state": "backfill", "profile_version": 2}
    answer_every_call(
        monkeypatch, 200, {"name": "handbook", "profile": APPLIED, "derivation": derivation}
    )
    assert run_source([*UPDATE, "--profile-file", _profile_file(tmp_path), "--apply"]) == 0
    assert capsys.readouterr().out.splitlines() == [
        "profile: version 2, digest links=0123456789abcdef, changed true",
        "backfill: started for profile version 2",
    ]


# ---- the transcription projection ----------------------------------------------------------


def _projection(**kw: Any) -> dict[str, Any]:
    """A Drive source's projection: 2.0 h a 28-day window, an hour a day, a local route."""
    return {
        "audio_hours_per_window": 2.0,
        "window_days": 28,
        "daily_quota_hours": 1.0,
        "fits": True,
        "files_counted": 3,
        "estimated": False,
        "cut": False,
        "backfill_hours": 2.0,
        "backfill_days": None,
        "backfill_days_at_quota": 2,
        "cost_usd_per_window": None,
        "backfill_cost_usd": None,
        "route": "local",
    } | kw


# A recording source's, on a priced remote route, past the quota.
RECORDING_PROJECTION = _projection(
    audio_hours_per_window=1234.5,
    window_days=30,
    daily_quota_hours=24.0,
    fits=False,
    backfill_hours=3703.5,
    backfill_days=90,
    backfill_days_at_quota=155,
    cost_usd_per_window=444.42,
    backfill_cost_usd=1333.26,
    route="remote",
)
DRIVE_LINES = [
    "About 2.0 h of audio to transcribe every 28 days; this namespace transcribes up to "
    "1.0 h a day.",
    "First sync: about 2.0 h of audio, about 2 days at the daily quota.",
]
RECORDING_LINES = [
    "About 1,234.5 h of audio to transcribe every 30 days, about $444.42; this namespace "
    "transcribes up to 24.0 h a day.",
    "First backfill: about 3,703.5 h of audio over the last 90 days, about 155 days at the "
    "daily quota, about $1,333.26.",
    "That is more than the daily quota transcribes in 30 days "
    "(knowledge_stt_daily_audio_seconds): meetings wait longer and longer for a transcript.",
]
MEETING_TRANSCRIPTS = (
    "These hours count meetings without a transcript file; one the store has a meeting "
    "transcript for is written from it and not transcribed (transcripts: all)."
)
NO_ROUTE = (
    "No transcriber serves audio or video on this deployment, so nothing is transcribed: "
    "each {item} is counted no_extractor. An operator enables one (the chart's "
    "transcriber.enabled, or audio and video routes in document_extractors_json)."
)


@pytest.mark.parametrize(
    ("projection", "lines"),
    [
        (_projection(), DRIVE_LINES),
        (RECORDING_PROJECTION, RECORDING_LINES),
        (
            _projection(cut=True, backfill_days_at_quota=1, backfill_hours=0.5),
            [
                "At least 2.0 h of audio to transcribe every 28 days; this namespace "
                "transcribes up to 1.0 h a day.",
                "First sync: at least 0.5 h of audio, about 1 day at the daily quota.",
            ],
        ),
        (
            _projection(daily_quota_hours=0.0, fits=False, backfill_days_at_quota=None),
            [
                "About 2.0 h of audio to transcribe every 28 days; this namespace transcribes "
                "up to 0.0 h a day.",
                "First sync: about 2.0 h of audio, and this namespace transcribes nothing "
                "until knowledge_stt_daily_audio_seconds is raised.",
                "That is more than the daily quota transcribes in 28 days "
                "(knowledge_stt_daily_audio_seconds): copies expire before they are "
                "transcribed again.",
            ],
        ),
        (_projection(route="none"), [NO_ROUTE.format(item="audio or video file")]),
        (
            _projection(route="none", backfill_days=30),
            [NO_ROUTE.format(item="meeting without a transcript")],
        ),
        (
            _projection(route="unpriced"),
            [
                "The remote transcriber has no price (knowledge_stt_price_per_minute_usd), so "
                "nothing is transcribed: each job ends stt_unpriced. A platform admin sets "
                "the price."
            ],
        ),
        (
            _projection(route="unread", estimated=True),
            [
                "About 2.0 h of audio to transcribe every 28 days; this namespace "
                "transcribes up to 1.0 h a day.",
                "First sync: about 2.0 h of audio, about 2 days at the daily quota.",
                "The transcriber could not be read just now, so its cost is not known.",
            ],
        ),
        (
            _projection(
                audio_hours_per_window=None,
                window_days=None,
                backfill_hours=30.0,
                backfill_days_at_quota=30,
                backfill_cost_usd=10.8,
                route="remote",
            ),
            [
                "Each audio or video file is transcribed once, as it is new or changed; this "
                "namespace transcribes up to 1.0 h a day.",
                "First sync: about 30.0 h of audio, about 30 days at the daily quota, about "
                "$10.80.",
            ],
        ),
        (
            _projection(window_days=30, backfill_days=30, meeting_transcripts=True),
            [
                "At most 2.0 h of audio to transcribe every 30 days; this namespace "
                "transcribes up to 1.0 h a day.",
                "First backfill: at most 2.0 h of audio over the last 30 days, about 2 days "
                "at the daily quota.",
                MEETING_TRANSCRIPTS,
            ],
        ),
        (
            _projection(window_days=30, backfill_days=30, meeting_transcripts=True, cut=True),
            [
                "At least 2.0 h of audio to transcribe every 30 days; this namespace "
                "transcribes up to 1.0 h a day.",
                "First backfill: at least 2.0 h of audio over the last 30 days, about 2 days "
                "at the daily quota.",
                MEETING_TRANSCRIPTS,
            ],
        ),
        (
            _projection(cut=True, estimated=True),
            [
                "At least 2.0 h of audio to transcribe every 28 days; this namespace "
                "transcribes up to 1.0 h a day.",
                "First sync: at least 2.0 h of audio, about 2 days at the daily quota.",
            ],
        ),
        (
            _projection(window_days=30, backfill_days=30, meeting_transcripts=True, estimated=True),
            [
                "About 2.0 h of audio to transcribe every 30 days; this namespace "
                "transcribes up to 1.0 h a day.",
                "First backfill: about 2.0 h of audio over the last 30 days, about 2 days "
                "at the daily quota.",
                MEETING_TRANSCRIPTS,
            ],
        ),
        (None, []),
    ],
    ids=[
        "drive",
        "recording",
        "cut",
        "no-quota",
        "none",
        "none-recording",
        "unpriced",
        "unread",
        "once",
        "meeting-transcripts",
        "meeting-transcripts-cut",
        "cut-estimated",
        "meeting-transcripts-estimated",
        "absent",
    ],
)
def test_the_transcription_projection_reads_as_sentences(
    projection: dict[str, Any] | None, lines: list[str]
) -> None:
    assert cli._transcription_lines(projection) == lines
    answer = {"transcription": projection, "transcription_unread": False}
    assert cli._projection_lines(answer) == lines


def test_a_projection_that_could_not_be_read_says_so() -> None:
    answer = {"transcription": None, "transcription_unread": True}
    assert cli._projection_lines(answer) == [
        "The audio and video this source transcribes could not be counted just now; a later "
        "dry run or check counts them."
    ]


def _drive_argv(tmp_path: Path) -> list[str]:
    argv = ["knowledge", "source", "add", "--namespace", "eng", "--org", "acme"]
    argv += ["--name", "calls", "--kind", "gdrive", "--link", LINK, "--include", "audio"]
    return [*argv, "--credential-file", _written(tmp_path, "key.json", '{"k": 1}')]


def test_a_drive_dry_run_prints_the_answer_then_its_projection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    answer = {"name": "calls", "dry_run": True, "transcription": _projection()}
    sent = _slack_server(monkeypatch, 200, answer)
    assert cli._cmd_add(_command([*_drive_argv(tmp_path), "--dry-run"])) == 0
    assert sent[0]["dry_run"] is True
    printed = capsys.readouterr()
    assert json.loads(printed.out)["transcription"] == _projection()
    assert printed.err.splitlines() == DRIVE_LINES


def test_a_recording_dry_run_prints_the_notice_then_its_projection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    answer = {"notice": PEOPLE_NOTICE, "dry_run": True, "transcription": RECORDING_PROJECTION}
    _slack_server(monkeypatch, 200, answer)
    assert cli._cmd_add(_command([*_recording_argv(tmp_path), "--dry-run"])) == 0
    lines = capsys.readouterr().err.strip().split("\n")
    assert lines[0] == "Give this notice to the people whose meetings this source reads:"
    assert lines[-len(RECORDING_LINES) :] == RECORDING_LINES
    command = lines[-len(RECORDING_LINES) - 1]
    assert lines[-len(RECORDING_LINES) - 2] == "Then add the source:"
    assert shlex.split(command)[-1] == "--participants-notified"
