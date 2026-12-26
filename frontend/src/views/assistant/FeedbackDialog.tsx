import { useEffect, useState } from "react";
import { Button } from "@clickhouse/click-ui/Button";
import { TextAreaField } from "@clickhouse/click-ui/TextAreaField";
import type { AnswerLabel } from "../../api/assistantChat";
import { getStewardship } from "../../api/stewardship";
import { ChoiceGroup, type ChoiceOption } from "../../components/ui/ChoiceGroup";
import { ExternalLink } from "../../components/ui/ExternalLink";
import { Modal, ModalFooter } from "../../components/ui/Modal";
import { Unavailable } from "../../components/ui/Unavailable";
import { fieldError } from "../../components/ui/fieldError";
import { docsUrl } from "../../lib/docsLinks";
import { fmtCount, fmtInt } from "../../lib/format";
import { useMounted } from "../../lib/hooks";
import { stewardName } from "../../lib/stewardship";
import type { Turn } from "./conversations";

/** What a send told the dialog: stored, failed (the thumbs said why), or refused for the
 *  note's length with the server's bound, which the dialog says on its note field. */
export type Sent = { ok: true } | { ok: false; noteLimit?: number };

type Choice = "wrong" | "partly_correct";

const CHOICES: readonly ChoiceOption<Choice | "">[] = [
  { value: "wrong", label: "Wrong" },
  { value: "partly_correct", label: "Partly correct" },
];

const FIRST = "Your thumbs-down is saved. Say what was wrong, or close.";
const AGAIN = "You sent feedback on this answer. Sending again replaces your earlier label and note.";
const NO_NOTES = "This server no longer takes notes. Clear the note and send your label.";
const TO_ADMINS = "A note goes to this namespace's admins, with your name.";
/** The owner line's read gives up after this long; Send never waits for it. */
const OWNER_READ_MS = 1500;

const characters = (n: number) => fmtCount(n, "character");

/** A note's length as the server counts it: code points, not UTF-16 units. */
const charCount = (s: string) => Array.from(s).length;

/** Who maintains what the answer rests on: the cited document's responsible account (its
 *  steward while it has no problem), read in the namespace the answer found it in, else the
 *  home namespace's steward; "" for nobody, and when a read fails or gives up. */
async function maintainer(
  home: { org: string; namespace: string },
  doc: { namespace: string; uri: string } | null,
  signal: AbortSignal,
): Promise<string> {
  try {
    const read = doc
      ? await getStewardship({ ...home, namespace: doc.namespace }, { kind: "document", uri: doc.uri }, { signal })
      : null;
    const item = read?.item;
    const who = item ? item.responsible || (item.problem ? "" : item.steward) : "";
    if (who) return who;
    const ns = await getStewardship(home, { kind: "namespace" }, { signal });
    return (ns.found && !ns.item?.problem && ns.item?.steward) || "";
  } catch {
    return "";
  }
}

/**
 * The feedback dialog a thumbs-down opens, over the Ask AI panel. On a first thumbs-down
 * `unsure` is already stored; on a press of the pressed thumbs-down it opens over the
 * stored label, which Send replaces, note and all, and **Remove my label** withdraws. It
 * offers Wrong and Partly correct and a note up to the answer's bound; a note with no
 * choice is sent as `unsure`. The note goes to the namespace's admins and is never kept in
 * the browser. Closing it sends nothing.
 */
export function FeedbackDialog({
  turn,
  org,
  namespace,
  noteChars,
  reopened,
  onSend,
  onRemove,
  onClose,
}: {
  turn: Turn;
  org: string;
  namespace: string;
  /** The answer's note bound when it answered; 0 shows no note field. */
  noteChars: number;
  /** The stored label on a press of the pressed thumbs-down; null on a first thumbs-down. */
  reopened: AnswerLabel | null;
  onSend: (label: Choice | "unsure", note: string) => Promise<Sent>;
  onRemove: () => Promise<unknown>;
  onClose: () => void;
}) {
  const mounted = useMounted();
  const [choice, setChoice] = useState<Choice | "">(
    reopened === "wrong" || reopened === "partly_correct" ? reopened : "",
  );
  const [note, setNote] = useState("");
  // The answer's bound, lowered to the server's when a send is refused for the note's length.
  const [bound, setBound] = useState(noteChars);
  const [sending, setSending] = useState<"send" | "remove" | null>(null);
  const [who, setWho] = useState("");
  const cited = turn.citations?.find((c) => c.kind === "doc" && c.verified && c.ref);
  const docRef = cited?.ref ?? "";
  // An answer can read several namespaces: the document's stewardship is read in its own.
  const docNamespace = cited?.namespace || namespace;

  // Read once as the dialog opens; closing it stops the read.
  useEffect(() => {
    const ctl = new AbortController();
    const timer = setTimeout(() => ctl.abort(), OWNER_READ_MS);
    const doc = docRef ? { namespace: docNamespace, uri: docRef } : null;
    void maintainer({ org, namespace }, doc, ctl.signal).then((found) => {
      clearTimeout(timer);
      if (!ctl.signal.aborted) setWho(found);
    });
    return () => {
      clearTimeout(timer);
      ctl.abort();
    };
  }, [org, namespace, docRef, docNamespace]);

  const text = note.trim();
  const length = charCount(text);
  const over = length > bound;
  const noteError = over ? (bound === 0 ? NO_NOTES : `A note is at most ${characters(bound)}.`) : null;
  const sendReason =
    noteError ?? (choice || length > 0 ? null : bound === 0 ? "Choose a label." : "Choose a label or write a note.");
  // Said from 90 percent of the bound, so a screen reader hears it near the limit only.
  const near = bound > 0 && length >= bound * 0.9;
  const owner = [who && `Maintained by ${stewardName(who)}.`, bound > 0 && TO_ADMINS].filter(Boolean).join(" ");

  const act = async (what: "send" | "remove", action: () => Promise<unknown>) => {
    setSending(what);
    try {
      await action();
    } finally {
      if (mounted.current) setSending(null);
    }
  };
  const send = () =>
    act("send", async () => {
      const sent = await onSend(choice || "unsure", text);
      if (!sent.ok && sent.noteLimit !== undefined) setBound(Math.min(bound, sent.noteLimit));
    });

  return (
    <Modal
      open
      onOpenChange={(open) => !open && !sending && onClose()}
      title="What was wrong with this answer?"
      description={reopened ? AGAIN : FIRST}
      className="w-full max-w-[520px]"
    >
      <div className="space-y-4">
        <ChoiceGroup<Choice | "">
          label="Your label"
          value={choice}
          onChange={setChoice}
          options={CHOICES}
          disabled={sending !== null}
        />
        {noteChars > 0 && (
          <div>
            {/* No maxLength: a pasted note is kept whole, and Send waits until it fits. */}
            <TextAreaField
              id="answer-feedback-note"
              label="What should it have said? (optional)"
              value={note}
              onChange={setNote}
              rows={4}
              disabled={sending !== null}
              {...fieldError("answer-feedback-note-error", noteError)}
            />
            {bound > 0 && (
              <>
                <p className={`mt-1 text-xs tabular-nums ${over ? "text-danger" : "text-text-muted"}`}>
                  {`${fmtInt(length)} / ${fmtInt(bound)}${over ? `, ${fmtInt(length - bound)} over` : ""}`}
                </p>
                <p className="sr-only" aria-live="polite">
                  {near ? (over ? `${characters(length - bound)} over` : `${characters(bound - length)} left`) : ""}
                </p>
              </>
            )}
          </div>
        )}
        {owner && <p className="m-0 text-sm text-text-muted">{owner}</p>}
        <ExternalLink href={docsUrl("features/dashboard.md", "answer-feedback")} size="sm">
          How answer feedback is used
        </ExternalLink>
      </div>
      <ModalFooter>
        {reopened && (
          <Button
            type="secondary"
            htmlType="button"
            onClick={() => void act("remove", onRemove)}
            loading={sending === "remove"}
            disabled={sending === "send"}
          >
            Remove my label
          </Button>
        )}
        <Button type="secondary" htmlType="button" onClick={onClose} disabled={sending !== null}>
          Cancel
        </Button>
        <Unavailable reason={sendReason}>
          <Button
            type="primary"
            htmlType="button"
            onClick={() => void send()}
            loading={sending === "send"}
            disabled={sending === "remove"}
          >
            Send
          </Button>
        </Unavailable>
      </ModalFooter>
    </Modal>
  );
}
