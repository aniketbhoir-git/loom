import { lazy, Suspense, useEffect, useState } from "react";
import { Badge } from "@clickhouse/click-ui/Badge";
import { Button } from "@clickhouse/click-ui/Button";
import { ButtonGroup } from "@clickhouse/click-ui/ButtonGroup";
import { Link } from "@clickhouse/click-ui/Link";
import { Table } from "@clickhouse/click-ui/Table";
import {
  listReports,
  type ReportKind,
  type ReportList,
  type ReportRow,
  type ReportState,
  type ReportTarget,
} from "../../api/reports";
import { NameBadge } from "../../components/AgentBadge";
import { TableSkeleton } from "../../components/Skeleton";
import { Chip, SectionHeading } from "../../components/ui";
import { ListState } from "../../components/ui/ListState";
import { queueReadSignal } from "./queueReadSignal";
import { ReportMissingButton } from "../../flows/ReportProblemButton";
import { ReviewItemLinks } from "./ReviewItemLinks";
import { ListTime } from "../../components/ui/ListTime";
import { ListToolbar } from "../../components/ui/ListToolbar";
import { callReason, needsLine } from "../../lib/callReason";
import { ApiError } from "../../lib/errors";
import { errorLine } from "../../lib/errorWords";
import { listTime } from "../../lib/format";
import { useAbortableEffect } from "../../lib/hooks";
import { useNamespaceRoleRead } from "../../lib/namespaceRole";
import { focusViewHeading } from "../../lib/place";
import {
  FILED_BY_ME,
  KIND_LABEL,
  kindLabel,
  noItemWords,
  OPEN_STATES,
  reportItem,
  requesterOutcome,
  STATE_LABEL,
  stateLabel,
  stateTone,
} from "../../lib/reportWords";
import { reviewDecided, setViewParam, urlParam, useIdentity, useStore } from "../../lib/state";
import { useOpReason } from "../../lib/useOpReason";
import { openButtonRows, useRowNav } from "../../lib/useRowNav";
import { MORE_SHOWN, useShowMore } from "../../lib/useShowMore";
import { ReportDrawer, revisionWords } from "./ReportDrawer";
import { ReportsByRevision } from "./ReportsByRevision";

// The Answers view's code loads when an admin first opens it.
const AnswerLabels = lazy(() => import("./AnswerLabels").then((m) => ({ default: m.AnswerLabels })));

/** The most reports one read lists, which is the most the server answers. */
const LISTED = 200;

const HEADERS = [
  { label: "Kind" },
  { label: "State" },
  { label: "Item" },
  { label: "Reporter" },
  { label: "Assignee" },
  { label: "Changed" },
];

// One empty list for every render before the first answer.
const NONE: ReportRow[] = [];
const STATES = Object.keys(STATE_LABEL) as ReportState[];
const KINDS = Object.keys(KIND_LABEL) as ReportKind[];
const STARTING_STATES: ReportState[] = [...OPEN_STATES];

const ROWS = { key: (r: ReportRow) => r.report_id, rows: openButtonRows };

const NOBODY = <span className="text-text-muted">—</span>;
const UPGRADE = "This filter is not available until the upgrade finishes";

type View = "list" | "revision" | "answers";
const VIEWS: { label: string; value: View }[] = [
  { label: "List", value: "list" },
  { label: "By revision", value: "revision" },
];

/** The Answers view's name, with the answer reports that wait when any do. */
export function answersLabel(waiting: number | null): string {
  return waiting ? `Answers (${waiting} waiting)` : "Answers";
}

/** The revision a row of the By revision view opened: its kind, key and version are sent
 *  with the filters in force, the version as the decimal text the server served. */
interface Opened {
  kind: "memory" | "document";
  key: string;
  version: string;
  /** The item and the revision as the row showed them. */
  label: string;
}

/** A row of the fold as the list's filter, or null for a row with no address or revision. */
function openedBy(row: ReportTarget): Opened | null {
  const key = row.target_key ?? "";
  const version = row.target_version_text ?? "";
  if (!key || !version) return null;
  const words = revisionWords(row.target_kind, version);
  const said = words === null ? "" : "time" in words ? listTime(words.time) : words.words;
  return { kind: row.target_kind, key, version, label: said ? `${key}, ${said}` : key };
}

/** What the address names: the report that is open, the item whose reports are listed, and
 *  the Answers view with the answer it is filtered to. */
const readAddress = () => ({
  report: urlParam("report"),
  key: urlParam("key"),
  answers: urlParam("reports_view") === "answers",
  answerRun: urlParam("answer_run"),
});

/**
 * Reports: the problem reports filed about the namespace's knowledge, as the server lists
 * them. A namespace administrator reads every report; anyone else reads the reports they
 * filed. Each row is a report's kind, its state, the item it is about, who filed it, who
 * took it and when it last changed, and opens the report, which holds the acts on it.
 *
 * The server filters, orders and cuts the list and decides whose reports the caller reads:
 * the panel draws the rows it answers, in its order, and never adds, removes or compares
 * one. The caller's role only chooses words and whether "Assigned to me" and "Filed by me"
 * are offered. It reads when the tab opens, for a role that reaches the list, when a filter
 * changes, on Retry, after an act on the open report and after a refused act that may mean
 * the report changed elsewhere. The open report and the item filter are the address's
 * (`report`, `key`); the other filters last as long as the panel.
 *
 * "By revision" shows the same reports folded by the revision they are about
 * (`ReportsByRevision`), under the same filters. A row of it opens the list filtered to
 * that row's kind, key and revision. The view chosen and the revision opened last as long
 * as the panel: a reload opens the list.
 *
 * "Answers", offered to an administrator, lists the namespace's labelled assistant answers
 * and the answer reports that wait (`AnswerLabels`). It is the address's
 * (`reports_view=answers`, with `answer_run` for one answer), so a link reaches a panel
 * that is already open, and a link to a report or an item's reports shows the list.
 * `startView` opens it as the panel opens, as the Review queue does when only answer
 * reports wait.
 */
export function ReportsPanel({ startView }: { startView?: "answers" } = {}) {
  const identity = useIdentity();
  const inspectedMemoryKey = useStore((s) => s.inspectedMemoryKey);
  const whoami = useStore((s) => s.whoami);
  const navSeq = useStore((s) => s.navSeq);
  const roleRead = useNamespaceRoleRead(identity.namespace);
  const listReason = useOpReason("knowledge.reports.list", identity.namespace);
  const canSubmit = callReason("knowledge.reports.submit", roleRead, whoami, identity.namespace) === null;
  const filing = canSubmit
    ? "To flag an issue, open a memory or document and choose Report a problem."
    : "Filing a report requires writer access to this namespace.";
  // Acting on a report takes an administrator, who also reads every report. Three cases:
  // an administrator; a caller known to be below one, who reads the reports they filed; and
  // a caller whose role the server decides, who is told nothing about whose reports these are.
  const administers = callReason("knowledge.reports.update", roleRead, whoami, identity.namespace) === null;
  const reporterOnly = needsLine("knowledge.reports.update", roleRead, whoami, identity.namespace) !== null;

  const [states, setStates] = useState<ReportState[]>(STARTING_STATES);
  const [kinds, setKinds] = useState<ReportKind[]>([]);
  const [mine, setMine] = useState(false);
  // `filed=me` in the address turns Filed by me on as the panel opens, read once: a sent
  // removal request's toast links here so.
  const [filed, setFiled] = useState(() => urlParam("filed") === "me");
  useEffect(() => {
    if (urlParam("filed") !== null) setViewParam("filed", null);
  }, []);
  const [view, setView] = useState<View>(() => (readAddress().answers || startView === "answers" ? "answers" : "list"));
  // `startView` opens Answers while the Review queue's first count asks for it; once it
  // asks no more, the list shows again, unless the address names Answers.
  useEffect(() => {
    if (startView === "answers") setView("answers");
    else if (!readAddress().answers) setView((v) => (v === "answers" ? "list" : v));
  }, [startView]);
  // Answers shows only to an administrator: before the role is known, and below it, the list.
  const onScreen: View = view === "answers" && !administers ? "list" : view;
  const reviewWork = useStore((s) => s.reviewWork[`${identity.org}/${identity.namespace}`]);
  const waiting = typeof reviewWork === "object" ? (reviewWork.counts.answer_report?.n ?? null) : null;
  // Read the revision counts again on each visit and after filing a report.
  const [folds, setFolds] = useState(0);
  const [opened, setOpened] = useState<Opened | null>(null);
  // Says why a filter went off by itself; the next filter change clears it.
  const [notice, setNotice] = useState<string | null>(null);
  const [address, setAddress] = useState(readAddress);
  // The report the address names was not found: a notice stands above the rows, no dialog.
  const [missing, setMissing] = useState(false);
  const [list, setList] = useState<ReportList | null>(null);
  const [error, setError] = useState<unknown>(null);
  const [reload, setReload] = useState(0);
  const assigned = mine && administers;
  // Offered to an administrator alone: anyone else already lists only the reports they filed.
  const filedMine = filed && administers;
  // The read asked for and the one the rows answer: a filter change keeps the rows, busy.
  const revision = opened ? `${opened.kind}:${opened.key}@${opened.version}` : "";
  const asked = `${states.join()}/${kinds.join()}/${assigned}/${filedMine}/${address.key ?? ""}/${revision}/${reload}`;
  const [answered, setAnswered] = useState<string | null>(null);
  const scope = { org: identity.org, namespace: identity.namespace };
  // A 403 for a read that carried a person filter may refuse the person: the server
  // resolves the caller's person only for those two filters. Both chips go off with the
  // server's words, and the read that starts, of the list or of the fold, answers without
  // them. True when the failure was taken that way.
  const refusedMine = (e: unknown): boolean => {
    if (!((assigned || filedMine) && e instanceof ApiError && e.status === 403)) return false;
    setNotice(errorLine(e, { read: true }));
    setMine(false);
    setFiled(false);
    return true;
  };

  // A link, Back and Forward change the address without remounting the panel.
  useEffect(() => {
    const sync = () => {
      const next = readAddress();
      setAddress(next);
      // The opened revision is one item's: an address that names another drops it.
      if (next.key !== null) setOpened((o) => (o !== null && o.key !== next.key ? null : o));
      // A link to Answers shows it; a link to a report or an item's reports shows the list.
      if (next.answers) setView("answers");
      else if (next.key !== null || next.report !== null) setView((v) => (v === "answers" ? "list" : v));
    };
    sync();
    window.addEventListener("popstate", sync);
    return () => window.removeEventListener("popstate", sync);
  }, [navSeq]);

  useAbortableEffect(
    (signal, live) => {
      setError(null);
      if (listReason) {
        // What is held may be another role's answer.
        setList(null);
        return;
      }
      // The fold and the answers are on screen in the rows' place and read for themselves.
      if (onScreen !== "list") return;
      listReports(scope, {
        states,
        kinds,
        targetKind: opened?.kind,
        targetKey: opened?.key ?? address.key ?? undefined,
        targetVersion: opened?.version,
        assignedToMe: assigned,
        filedByMe: filedMine,
        limit: LISTED,
        signal: queueReadSignal(signal),
      })
        .then((r) => {
          if (!live()) return;
          // A server a release behind names the filter among the inputs it ignored and lists
          // every report: the chip goes off, and the read that starts brings the rows.
          if (assigned && r.ignored_args?.includes("assigned_to_me")) {
            setNotice(UPGRADE);
            setMine(false);
            return;
          }
          if (filedMine && r.ignored_args?.includes("filed_by_me")) {
            setNotice(UPGRADE);
            setFiled(false);
            return;
          }
          // Likewise the revision: the answer holds every revision's reports, which are
          // never drawn under the revision's chip.
          if (opened && r.ignored_args?.includes("target_version")) {
            setNotice(UPGRADE);
            setOpened(null);
            return;
          }
          setList(r);
          setAnswered(asked);
        })
        .catch((e: unknown) => {
          if (!live()) return;
          if (refusedMine(e)) return;
          setError(e);
          setAnswered(asked);
        });
    },
    [identity.org, identity.namespace, asked, listReason, onScreen],
  );

  const reports = list?.reports ?? NONE;
  const { shown, list: box, moreLabel, showMore } = useShowMore<ReportRow, HTMLDivElement>(reports, MORE_SHOWN, ROWS);
  // The rows are one tab stop, as every row list (lib/useRowNav); a report's dialog or the
  // memory drawer over them owns the keys while it is open. A report that was not found
  // opens no dialog.
  const nav = useRowNav({
    enabled: onScreen === "list" && !inspectedMemoryKey && (address.report === null || missing) && shown.length > 0,
  });

  if (listReason) return <p className="m-0 text-sm text-text-muted">{listReason}</p>;
  // The server's refusal of the queue itself, in its words: asking again would be refused
  // again.
  if (error instanceof ApiError && error.status === 403)
    return <p className="m-0 text-sm text-text-muted">{errorLine(error, { read: true })}</p>;

  const openReport = (id: string | null) => {
    setViewParam("report", id);
    setAddress((a) => ({ ...a, report: id }));
  };
  const dropKey = () => {
    setViewParam("key", null);
    setAddress((a) => ({ ...a, key: null }));
  };
  // Each filter the person changes clears the notice; the chip going off by itself does not.
  const filter = (change: () => void) => {
    setNotice(null);
    change();
  };
  const toggle =
    <T,>(value: T) =>
    (on: T[]) =>
      on.includes(value) ? on.filter((v) => v !== value) : [...on, value];
  const allTargets = kinds.length === 0 && !assigned && !filedMine && address.key === null && opened === null;
  const starting =
    allTargets && states.length === STARTING_STATES.length && STARTING_STATES.every((s) => states.includes(s));
  const allStates = allTargets && (states.length === 0 || states.length === STATES.length);
  const clear = () =>
    filter(() => {
      setStates(STARTING_STATES);
      setKinds([]);
      setMine(false);
      setFiled(false);
      setOpened(null);
      dropKey();
    });
  // Choosing "By revision", also again, reads the whole fold: the opened revision goes.
  // Answers is written to the address; the other two drop it and its answer.
  const choose = (next: View) =>
    filter(() => {
      setView(next);
      setViewParam("reports_view", next === "answers" ? "answers" : null);
      if (next !== "answers") {
        setViewParam("answer_run", null);
        setAddress((a) => ({ ...a, answers: false, answerRun: null }));
      }
      if (next === "revision") {
        setOpened(null);
        setFolds((n) => n + 1);
      }
    });
  const dropAnswerRun = () => {
    setViewParam("answer_run", null);
    setAddress((a) => ({ ...a, answerRun: null }));
  };
  const openRevision = (row: ReportTarget) => {
    const next = openedBy(row);
    if (next === null) return;
    filter(() => {
      setOpened(next);
      setView("list");
    });
    // The button pressed leaves with its table.
    focusViewHeading();
  };
  // "None" is said only of an answer to the filters in force.
  const reading = list === null || (answered !== asked && reports.length === 0);

  return (
    <div className="space-y-3">
      <ReportDrawer
        org={identity.org}
        namespace={identity.namespace}
        reportId={address.report}
        onClose={() => openReport(null)}
        onOpen={openReport}
        onMissing={setMissing}
        onChanged={() => setReload((n) => n + 1)}
      />
      {reporterOnly && <SectionHeading label="Reports you filed" level={2} />}
      <ReportMissingButton
        place={identity}
        onFiled={() => {
          reviewDecided();
          setReload((n) => n + 1);
          setFolds((n) => n + 1);
        }}
      />
      <ListToolbar label="Report filters" search={false}>
        {/* The filters scroll sideways in their own box, so the bar keeps its one row at any
            width; its 4 px padding (outside the bar's layout, by the negative margin) is the
            focus ring's room. */}
        <div className="-m-1 flex min-w-0 items-center gap-4 overflow-x-auto p-1">
          <span className="shrink-0">
            <ButtonGroup
              aria-label="Reports view"
              options={administers ? [...VIEWS, { label: answersLabel(waiting), value: "answers" }] : VIEWS}
              selected={onScreen}
              onClick={(value) => choose(value === "revision" || value === "answers" ? value : "list")}
            />
          </span>
          {onScreen !== "answers" && (
            <>
              {/* biome-ignore lint/a11y/useSemanticElements: a fieldset draws a frame the filter row has none of */}
              <span role="group" aria-label="State" className="flex shrink-0 items-center gap-2">
                {STATES.map((state) => (
                  <Chip
                    key={state}
                    label={stateLabel(state)}
                    selected={states.includes(state)}
                    onClick={() => filter(() => setStates(toggle(state)))}
                  />
                ))}
              </span>
              {/* biome-ignore lint/a11y/useSemanticElements: a fieldset draws a frame the filter row has none of */}
              <span role="group" aria-label="Kind" className="flex shrink-0 items-center gap-2">
                {KINDS.map((kind) => (
                  <Chip
                    key={kind}
                    label={kindLabel(kind)}
                    selected={kinds.includes(kind)}
                    onClick={() => filter(() => setKinds(toggle(kind)))}
                  />
                ))}
              </span>
              {administers && (
                <Chip
                  label="Assigned to me"
                  selected={mine}
                  onClick={() => filter(() => setMine((v) => !v))}
                  className="shrink-0"
                />
              )}
              {administers && (
                <Chip
                  label={FILED_BY_ME}
                  selected={filed}
                  onClick={() => filter(() => setFiled((v) => !v))}
                  className="shrink-0"
                />
              )}
              {address.key !== null && (
                <span className="flex max-w-80 shrink-0">
                  <Chip
                    label={address.key}
                    mono
                    onRemove={() => {
                      filter(dropKey);
                      // The button pressed leaves with its chip.
                      focusViewHeading();
                    }}
                    removeLabel="Remove the item filter"
                  />
                </span>
              )}
              {opened !== null && (
                <span className="flex max-w-80 shrink-0">
                  <Chip
                    label={opened.label}
                    mono
                    onRemove={() => {
                      filter(() => setOpened(null));
                      // The button pressed leaves with its chip.
                      focusViewHeading();
                    }}
                    removeLabel="Remove the revision filter"
                  />
                </span>
              )}
            </>
          )}
          {/* Mounted empty, so the line is announced when the chip goes off. */}
          <span role="status" className="shrink-0 whitespace-nowrap text-xs text-text-muted">
            {notice}
          </span>
        </div>
      </ListToolbar>
      {onScreen === "answers" ? (
        <Suspense fallback={<TableSkeleton label="Loading answer labels" />}>
          <AnswerLabels
            org={identity.org}
            namespace={identity.namespace}
            run={address.answerRun}
            waiting={waiting}
            onDropRun={dropAnswerRun}
          />
        </Suspense>
      ) : onScreen === "revision" ? (
        <ReportsByRevision
          org={identity.org}
          namespace={identity.namespace}
          filters={{
            states,
            kinds,
            targetKey: address.key ?? undefined,
            assignedToMe: assigned,
            filedByMe: filedMine,
          }}
          filtered={!starting}
          again={folds}
          keys={!inspectedMemoryKey && (address.report === null || missing)}
          refused={refusedMine}
          onOpen={openRevision}
          onClear={clear}
        />
      ) : error ? (
        <ListState kind="error" things="reports" error={error} onRetry={() => setReload((n) => n + 1)} />
      ) : reading ? (
        <TableSkeleton label="Loading reports" />
      ) : reports.length === 0 && starting ? (
        <ListState
          kind="empty"
          icon="flag"
          title="No open reports"
          description={`Resolved and dismissed reports are hidden. ${filing}`}
          action={{
            label: "Show all reports",
            onClick: () => {
              filter(() => setStates(STATES));
              focusViewHeading();
            },
          }}
          actions={canSubmit && <ReviewItemLinks />}
        />
      ) : reports.length === 0 && allStates ? (
        <ListState
          kind="empty"
          icon="flag"
          title={reporterOnly ? "You haven’t filed any reports" : "No reports"}
          description={`No reports are visible across all states. ${filing}`}
          actions={canSubmit && <ReviewItemLinks />}
        />
      ) : reports.length === 0 ? (
        <ListState kind="filtered" things="reports" onClear={clear} />
      ) : (
        <>
          <div ref={nav}>
            <div ref={box}>
              <Table
                aria-label="Reports"
                aria-busy={answered !== asked || undefined}
                size="sm"
                headers={HEADERS}
                rows={shown.map((r) => ({
                  id: r.report_id,
                  items: [
                    { label: kindLabel(r.kind) },
                    { label: <Badge text={stateLabel(r.state)} state={stateTone(r.state)} size="sm" /> },
                    {
                      label: (
                        <span className="flex min-w-0 flex-col items-start gap-1">
                          <Link
                            component="button"
                            type="button"
                            data-row-open=""
                            data-key={r.report_id}
                            data-focus-key={`report:${r.report_id}`}
                            size="sm"
                            weight={noItemWords(r) === null ? "mono" : undefined}
                            className="min-w-0 max-w-full break-all text-left"
                            onClick={() => openReport(r.report_id)}
                          >
                            {reportItem(r)}
                          </Link>
                          {/* What was done about the caller's own removal request. */}
                          {(reporterOnly || filedMine) && requesterOutcome(r) && (
                            <span className="text-xs text-text-muted">{requesterOutcome(r)}</span>
                          )}
                        </span>
                      ),
                      overflowMode: "wrap",
                    },
                    { label: r.reporter ? <NameBadge name={r.reporter} quiet /> : NOBODY },
                    { label: r.assignee ? <NameBadge name={r.assignee} quiet /> : NOBODY },
                    { label: <ListTime time={r.updated_at} quiet /> },
                  ],
                }))}
              />
            </div>
          </div>
          {moreLabel && (
            <Button type="secondary" htmlType="button" onClick={showMore}>
              {moreLabel}
            </Button>
          )}
          {list?.truncated === true && (
            <p className="m-0 text-xs text-text-muted">
              Showing the {LISTED} changed most recently; narrow the filters to see the rest
            </p>
          )}
        </>
      )}
    </div>
  );
}
