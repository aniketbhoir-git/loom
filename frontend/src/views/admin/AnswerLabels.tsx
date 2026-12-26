import { useRef, useState } from "react";
import { Badge } from "@clickhouse/click-ui/Badge";
import { Button } from "@clickhouse/click-ui/Button";
import { Select } from "@clickhouse/click-ui/Select";
import { Table } from "@clickhouse/click-ui/Table";
import {
  answerLabelWords,
  closeAnswerFeedback,
  listAnswerFeedback,
  type AnswerCitedItem,
  type AnswerFeedbackItem,
  type AnswerLabelItem,
  type LabelerKind,
} from "../../api/answerFeedback";
import type { AnswerLabel } from "../../api/assistantChat";
import { NameBadge } from "../../components/AgentBadge";
import { TableSkeleton } from "../../components/Skeleton";
import { toastError } from "../../components/Toast";
import { Chip, Summary, Unavailable } from "../../components/ui";
import { BusyButton } from "../../components/ui/BusyButton";
import { ChoiceGroup } from "../../components/ui/ChoiceGroup";
import { ListState } from "../../components/ui/ListState";
import { ListTime } from "../../components/ui/ListTime";
import { ReportProblemButton } from "../../flows/ReportProblemButton";
import { useAbortableEffect } from "../../lib/hooks";
import { isOpAbsent } from "../../lib/opAbsent";
import { focusViewHeading } from "../../lib/place";
import { reviewDecided, useStore } from "../../lib/state";
import { useLastPageFocus } from "../../lib/useLastPageFocus";

/** The answers one read lists. */
const PAGE = 50;

type Show = "waiting" | "all";
const SHOWS = [
  { value: "waiting", label: "Waiting" },
  { value: "all", label: "All answers" },
] as const;
/** The labels the chips filter on, in the order they show. */
const LABELS: readonly AnswerLabel[] = ["wrong", "partly_correct", "unsure", "correct"];
const LABELERS: { value: LabelerKind | "any"; label: string }[] = [
  { value: "any", label: "Any" },
  { value: "person", label: "Person" },
  { value: "automation", label: "Automation" },
  { value: "judge", label: "Judge" },
];
const HEADERS = [{ label: "Answered" }, { label: "Label" }, { label: "Labels" }, { label: "Cited items" }];

export const WITHHELD = "Note hidden: the answer read a namespace you can't read.";
export const CLOSE_WITHHELD =
  "The note is hidden from you because the answer read a namespace you can't read. An admin who can read it closes it.";
export const UPGRADE = "Answer labels are not available until the upgrade finishes";

interface Page {
  /** The read the rows answer. */
  asked: string;
  items: AnswerFeedbackItem[];
  next: string;
}

/**
 * Reports → Answers: the namespace's labelled assistant answers, for its admins. **Waiting**
 * lists the answers with an answer report, a person's thumbs-down with a note that no admin
 * closed, over the whole retention; **All answers** lists every labelled answer of the
 * server's window, with the label and labeler filters. `run` (the address's `answer_run`)
 * narrows the list to one answer: a new one shows under All answers with no filter, so a
 * linked answer shows whatever was in force.
 *
 * Each answer names the items it cited that the caller reads: after a person's `wrong`,
 * which files a review draft on each, with a link to that item's reports; otherwise with
 * Report a problem. Close settles a waiting label for an admin who reads its note; the
 * server refuses anyone else, and the control says why for a note it withholds.
 */
export function AnswerLabels({
  org,
  namespace,
  run,
  waiting,
  onDropRun,
}: {
  org: string;
  namespace: string;
  run: string | null;
  /** The answer reports the worklist counts; null when not known. */
  waiting: number | null;
  onDropRun: () => void;
}) {
  const [show, setShow] = useState<Show>(waiting && !run ? "waiting" : "all");
  const [labels, setLabels] = useState<AnswerLabel[]>([]);
  const [labeler, setLabeler] = useState<LabelerKind | "any">("any");
  // Whether Show is decided: by the count known as the view opens, a run asked for, or the
  // person's choice. Until then the count's first answer decides it, since a reload or a
  // copied link can open the view before the count lands.
  const [decided, setDecided] = useState(waiting !== null || !!run);
  if (!decided && waiting !== null) {
    setDecided(true);
    if (waiting > 0) setShow("waiting");
  }
  // A run a link names shows whatever the filters were: they go, and All answers shows.
  const [linked, setLinked] = useState(run);
  if (run !== linked) {
    setLinked(run);
    if (run) {
      setDecided(true);
      setShow("all");
      setLabels([]);
      setLabeler("any");
    }
  }
  const [page, setPage] = useState<Page | null>(null);
  const [error, setError] = useState<unknown>(null);
  const [moreError, setMoreError] = useState<unknown>(null);
  const [loadingMore, setLoadingMore] = useState(false);
  const [reload, setReload] = useState(0);
  const body = {
    org,
    namespace,
    include_notes: true,
    limit: PAGE,
    // Waiting shows no label or labeler filter, so it sends none: a hidden one would hide
    // reports with nothing on screen to clear it.
    ...(show === "waiting"
      ? { open_only: true }
      : {
          ...(labels.length > 0 ? { labels } : {}),
          ...(labeler !== "any" ? { labeler_kind: labeler } : {}),
        }),
    ...(run ? { run_id: run } : {}),
  };
  const asked = `${JSON.stringify(body)}/${reload}`;
  // The read that Load more continues: a later filter change drops what it answers.
  const current = useRef(asked);
  current.current = asked;

  useAbortableEffect(
    (signal, live) => {
      setError(null);
      setMoreError(null);
      listAnswerFeedback(body, signal)
        .then((p) => live() && setPage({ asked, items: p.items, next: p.next_cursor }))
        .catch((e: unknown) => {
          if (!live()) return;
          setError(e);
          setPage(null);
        });
    },
    [asked],
  );

  const box = useRef<HTMLDivElement>(null);
  const items = page?.items ?? [];
  const markShown = useLastPageFocus({
    loading: loadingMore,
    more: !!page?.next,
    rows: () =>
      Array.from(box.current?.querySelectorAll<HTMLElement>("[data-answer-run]") ?? []).map((el) => [
        el.dataset.answerRun ?? "",
        el,
      ]),
    fallback: () => {
      focusViewHeading();
      return null;
    },
  });
  const loadMore = () => {
    if (!page?.next) return;
    const from = page;
    markShown(from.items.map((i) => i.run_id));
    setLoadingMore(true);
    setMoreError(null);
    listAnswerFeedback({ ...body, cursor: from.next })
      .then((p) => {
        if (current.current !== from.asked) return;
        setPage({ asked: from.asked, items: [...from.items, ...p.items], next: p.next_cursor });
      })
      .catch((e: unknown) => current.current === from.asked && setMoreError(e))
      .finally(() => setLoadingMore(false));
  };
  const closed = () => {
    reviewDecided();
    setReload((n) => n + 1);
  };

  if (error && isOpAbsent(error)) return <p className="m-0 text-sm text-text-muted">{UPGRADE}</p>;
  const toggle = (label: AnswerLabel) =>
    setLabels((on) => (on.includes(label) ? on.filter((l) => l !== label) : [...on, label]));
  const reading = page === null || (page.asked !== asked && items.length === 0);

  return (
    <div className="space-y-3">
      <div className="flex flex-wrap items-center gap-4">
        <ChoiceGroup
          label="Show"
          inline
          value={show}
          onChange={(next) => {
            setDecided(true);
            setShow(next);
          }}
          options={SHOWS}
        />
        {show === "all" && (
          <>
            {/* biome-ignore lint/a11y/useSemanticElements: a fieldset draws a frame the filter row has none of */}
            <span role="group" aria-label="Label" className="flex shrink-0 items-center gap-2">
              {LABELS.map((label) => (
                <Chip
                  key={label}
                  label={answerLabelWords(label)}
                  selected={labels.includes(label)}
                  onClick={() => toggle(label)}
                />
              ))}
            </span>
            <Select
              label="Labeler"
              value={labeler}
              onSelect={(v) => setLabeler(v as LabelerKind | "any")}
              triggerProps={{ "aria-label": "Labeler" }}
            >
              {LABELERS.map((k) => (
                <Select.Item key={k.value} value={k.value}>
                  {k.label}
                </Select.Item>
              ))}
            </Select>
          </>
        )}
        {run && (
          <span className="flex max-w-80 shrink-0">
            <Chip
              label={run}
              mono
              onRemove={() => {
                onDropRun();
                // The button pressed leaves with its chip.
                focusViewHeading();
              }}
              removeLabel="Remove the answer filter"
            />
          </span>
        )}
      </div>
      {error ? (
        <ListState kind="error" things="answer labels" error={error} onRetry={() => setReload((n) => n + 1)} />
      ) : !reading && items.length === 0 ? (
        <p className="m-0 text-sm text-text-muted">
          {run
            ? "This answer has no label."
            : show === "waiting"
              ? "No answer reports wait."
              : "No labelled answers in this window."}
        </p>
      ) : (
        <>
          <div ref={box}>
            <Table
              aria-label="Answer labels"
              aria-busy={(page !== null && page.asked !== asked) || undefined}
              size="sm"
              headers={HEADERS}
              noDataMessage={reading ? <TableSkeleton label="Loading answer labels" /> : undefined}
              rows={(reading ? [] : items).map((item) => ({
                id: item.run_id,
                items: [
                  {
                    label: (
                      <span className="flex flex-col gap-1">
                        <ListTime time={item.answered_at} quiet />
                        <span
                          className="break-all font-mono text-xs text-text-muted"
                          data-answer-run={item.run_id}
                          // The row's first stop when the last page hands the focus over.
                          tabIndex={-1}
                        >
                          {item.run_id}
                        </span>
                      </span>
                    ),
                    overflowMode: "wrap",
                  },
                  { label: <Effective item={item} />, overflowMode: "wrap" },
                  {
                    label: <Labels org={org} item={item} waitingOnly={show === "waiting"} onClosed={closed} />,
                    overflowMode: "wrap",
                  },
                  { label: <Cited org={org} item={item} />, overflowMode: "wrap" },
                ],
              }))}
            />
          </div>
          {moreError ? <ListState kind="error" things="answer labels" error={moreError} onRetry={loadMore} /> : null}
          {page?.next && (
            <BusyButton type="secondary" htmlType="button" busy={loadingMore} onClick={loadMore}>
              Load more
            </BusyButton>
          )}
        </>
      )}
    </div>
  );
}

/** The label the answer counts, with its labeler's kind, and whether a label waits. */
function Effective({ item }: { item: AnswerFeedbackItem }) {
  return (
    <span className="flex flex-col items-start gap-1">
      <span>
        {answerLabelWords(item.effective.label)}{" "}
        <span className="text-xs text-text-muted">{item.effective.labeler_kind}</span>
      </span>
      {item.labels.some((l) => l.waiting) && <Badge text="Waiting" state="warning" size="sm" />}
    </span>
  );
}

/** Every labeler's latest label. Under Waiting the waiting labels show open and the rest
 *  behind a disclosure; under All answers every label is behind one. */
function Labels({
  org,
  item,
  waitingOnly,
  onClosed,
}: {
  org: string;
  item: AnswerFeedbackItem;
  waitingOnly: boolean;
  onClosed: () => void;
}) {
  const open = waitingOnly ? item.labels.filter((l) => l.waiting) : [];
  const rest = item.labels.filter((l) => !open.includes(l));
  const line = (l: AnswerLabelItem) => (
    <LabelLine key={`${l.labeler_kind}/${l.labeler}`} org={org} run={item.run_id} label={l} onClosed={onClosed} />
  );
  return (
    <div className="flex flex-col gap-2">
      {open.map(line)}
      {rest.length > 0 && (
        <details>
          <Summary>
            {open.length > 0
              ? `${rest.length} other label${rest.length === 1 ? "" : "s"}`
              : `${rest.length} label${rest.length === 1 ? "" : "s"}`}
          </Summary>
          <div className="mt-1 flex flex-col gap-2">{rest.map(line)}</div>
        </details>
      )}
    </div>
  );
}

/** One label: its words, labeler, kind and time, its note or why it is withheld, its state,
 *  and Close on a waiting one. */
function LabelLine({
  org,
  run,
  label,
  onClosed,
}: {
  org: string;
  run: string;
  label: AnswerLabelItem;
  onClosed: () => void;
}) {
  const [busy, setBusy] = useState(false);
  const close = () => {
    setBusy(true);
    closeAnswerFeedback({ org, run_id: run, labeler: label.labeler })
      .then(onClosed)
      .catch((e: unknown) => toastError("Not closed", e))
      .finally(() => setBusy(false));
  };
  return (
    <div className="flex flex-col items-start gap-1">
      <span className="flex flex-wrap items-center gap-2">
        <span>{answerLabelWords(label.label)}</span>
        <NameBadge name={label.labeler} quiet />
        <span className="text-xs text-text-muted">{label.labeler_kind}</span>
        <ListTime time={label.recorded_at} quiet />
        {label.waiting ? (
          <Badge text="Waiting" state="warning" size="sm" />
        ) : label.closed ? (
          <Badge text="Closed" state="neutral" size="sm" />
        ) : null}
      </span>
      {label.note_withheld ? (
        <span className="text-xs text-text-muted">{WITHHELD}</span>
      ) : label.note ? (
        <span className="whitespace-pre-wrap break-words text-sm">{label.note}</span>
      ) : null}
      {label.waiting && (
        <Unavailable reason={label.note_withheld ? CLOSE_WITHHELD : null}>
          <BusyButton
            type="secondary"
            htmlType="button"
            busy={busy}
            onClick={close}
            aria-label={`Close report from ${label.labeler}`}
          >
            Close
          </BusyButton>
        </Unavailable>
      )}
    </div>
  );
}

/** The items the answer cited that the caller reads, each opened as a run's read list opens
 *  one, with its reports after a person's `wrong` and Report a problem otherwise; and how
 *  many it cited elsewhere. */
function Cited({ org, item }: { org: string; item: AnswerFeedbackItem }) {
  const drafted = item.labels.some((l) => l.labeler_kind === "person" && l.label === "wrong");
  if (item.cited_items.length === 0 && item.cited_hidden === 0)
    return <span className="text-text-muted">The answer cited no document or memory.</span>;
  return (
    <div className="flex flex-col gap-2">
      {item.cited_items.map((c) => (
        <CitedLine key={`${c.kind}/${c.namespace}/${c.key}/${c.version}`} org={org} item={c} drafted={drafted} />
      ))}
      {item.cited_hidden > 0 && (
        <span className="text-xs text-text-muted">{`and ${item.cited_hidden} in namespaces you can't read`}</span>
      )}
    </div>
  );
}

function CitedLine({ org, item, drafted }: { org: string; item: AnswerCitedItem; drafted: boolean }) {
  const inspect = useStore((s) => s.inspect);
  const openDocument = useStore((s) => s.openDocument);
  const navigate = useStore((s) => s.navigate);
  const pageNamespace = useStore((s) => s.identity?.namespace);
  const what = item.kind === "document" ? `Document, revision ${item.version}` : `Memory, version ${item.version}`;
  return (
    <div className="flex flex-wrap items-center gap-2">
      {item.kind === "memory" ? (
        <Chip
          label={item.key}
          mono
          tip="Open this memory"
          onClick={() => inspect(item.key, { agent: "*", namespace: item.namespace })}
        />
      ) : item.namespace === pageNamespace ? (
        <Chip
          label={item.key}
          mono
          tip="Open this document on the Documents page"
          onClick={() => openDocument(item.key)}
        />
      ) : (
        <Chip label={item.key} mono />
      )}
      <span className="text-xs text-text-muted">{what}</span>
      {drafted ? (
        <Button
          type="empty"
          htmlType="button"
          onClick={() =>
            navigate("admin:review_queue", { query: { tab: "reports", key: item.key }, namespace: item.namespace })
          }
        >
          Open its reports
          <span className="sr-only">{`: ${item.key}`}</span>
        </Button>
      ) : (
        <ReportProblemButton
          place={{ org, namespace: item.namespace }}
          target={
            item.kind === "document"
              ? { kind: "document", uri: item.key }
              : { kind: "memory", key: item.key, agent: "*" }
          }
          read={{
            write:
              item.kind === "document" ? { kind: "document", docId: "", revision: 0 } : { kind: "memory", sha256: "" },
          }}
        />
      )}
    </div>
  );
}
