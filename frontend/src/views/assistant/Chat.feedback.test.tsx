// The thumbs under an Ask AI answer and the feedback dialog a thumbs-down opens. A label is
// `POST /v1/assistant.feedback.submit` with the answer's run id (`run_id` in the stream's
// `loom.done` completion); the dialog's owner line reads `stewardship.get`. Ask again
// streams a new answer from `/v1/assistant/chat/completions`.
import { act, cleanup, render, screen, waitFor, within } from "../../test/rtl";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

vi.mock("../../components/Toast", async (importOriginal) => ({
  ...(await importOriginal<typeof import("../../components/Toast")>()),
  toast: vi.fn(),
  toastError: vi.fn(),
  toastErrorLine: vi.fn(),
}));

import { CHAT_PATH, type Completion } from "../../api/assistantChat";
import { toast, toastError, toastErrorLine } from "../../components/Toast";
import { ApiError } from "../../lib/errors";
import { useStore } from "../../lib/state";
import { axeViolations } from "../../test/axe";
import { AssistantChat } from "./Chat";
import { resetChat, useChat } from "./chatStore";
import { adoptEpoch, readConversation, type Turn } from "./conversations";

const RUN = `assistant-${"0".repeat(32)}`;
const enc = new TextEncoder();
const alice = { subject: "alice", org: "acme", scope: "-", user: "-" };
const HELP = "https://loom.clickhouse.com/docs/features/dashboard#answer-feedback";
const TO_ADMINS = "A note goes to this namespace's admins, with your name.";

/** The completion of an answer from a server that predates labels: its cost, time and run. */
const plain: Completion = { costUsd: 0.0123, costStatus: "reported", durationMs: 900, runId: RUN };
/** The completion of an answer whose run takes a label, with a note of up to 500 characters. */
const ran = (over: Partial<Completion> = {}): Completion => ({
  ...plain,
  feedbackRecorded: true,
  feedbackNoteChars: 500,
  ...over,
});

const done = (over: Partial<Turn> = {}): Turn => ({
  id: "t1",
  question: "When do invoices go out?",
  answer: "On Fridays.",
  state: "done",
  completion: ran(),
  at: 1,
  ...over,
});

const json = (body: unknown, status = 200) =>
  new Response(JSON.stringify(body), {
    status,
    headers: { "Content-Type": "application/json", "X-Request-Id": "req-7" },
  });
const refusal = (status: number, detail: object) => () => json({ detail }, status);
const stored =
  (label: string, drafts = 0) =>
  () =>
    json({ run_id: RUN, label, labeler_kind: "person", recorded_at: "2026-01-01T00:00:00", drafts_opened: drafts });

type Submit = { org: string; run_id: string; label: string; note?: string };
let submits: Submit[] = [];
/** The submit answers in order; with none queued, the label is stored. */
let answers: Array<() => Response | Promise<Response>> = [];
let steward: (target: Record<string, unknown>, signal?: AbortSignal) => Response | Promise<Response> = () =>
  json({ found: false });
/** The answers Ask again streams, in order. */
let chats: Array<() => Response> = [];

beforeEach(() => {
  submits = [];
  answers = [];
  chats = [];
  steward = () => json({ found: false });
  localStorage.setItem("loom_token_v1", "session-token");
  adoptEpoch(null);
  resetChat(alice);
  useStore.setState({ view: "memories", identity: { org: "acme", namespace: "team", agent: "loom-ui" } });
  vi.stubGlobal(
    "fetch",
    vi.fn(async (url: string, init: RequestInit) => {
      const { consumer: _every, ...body } = JSON.parse(String(init.body));
      if (url === "/v1/stewardship.get") return steward(body, init.signal ?? undefined);
      const chat = url === CHAT_PATH ? chats.shift() : undefined;
      if (chat) return chat();
      if (url !== "/v1/assistant.feedback.submit") throw new Error(`unexpected ${url}`);
      submits.push(body);
      return (answers.shift() ?? stored(body.label))();
    }),
  );
});
afterEach(() => {
  cleanup();
  vi.useRealTimers();
  vi.unstubAllGlobals();
  vi.mocked(toast).mockClear();
  vi.mocked(toastError).mockClear();
  vi.mocked(toastErrorLine).mockClear();
  localStorage.clear();
});

function show(turns: Turn[] = [done()], blocked: string | null = null) {
  useChat.setState({ id: "c1", namespace: "team", turns });
  return render(<AssistantChat namespace="team" blocked={blocked} />);
}

const up = () => screen.getByRole("button", { name: "Good answer, answer 1" });
const down = () => screen.getByRole("button", { name: "Bad answer, answer 1" });
const dialog = () => screen.findByRole("dialog", { name: "What was wrong with this answer?" });
const send = () => within(screen.getByRole("dialog")).getByRole("button", { name: "Send" });
const note = () => screen.getByLabelText("What should it have said? (optional)");
const turnOf = () => useChat.getState().turns[0];

/** A first thumbs-down: `unsure` stored, then the dialog. */
async function thumbsDown() {
  const user = userEvent.setup();
  await user.click(down());
  await dialog();
  return user;
}

describe("the thumbs", () => {
  it("show on a finished answer whose run the server recorded, and on no other", () => {
    show([
      done({ id: "a" }),
      done({ id: "b", completion: undefined }),
      done({ id: "c", completion: ran({ feedbackRecorded: false, feedbackNoteChars: 0 }) }),
      done({ id: "d", completion: plain }),
      done({ id: "e", state: "answering" }),
      done({ id: "f", completion: ran({ runId: undefined }) }),
    ]);
    expect(screen.getByRole("button", { name: "Good answer, answer 1" })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Bad answer, answer 1" })).toBeInTheDocument();
    expect(screen.getAllByRole("button", { name: /^Good answer/ })).toHaveLength(1);
    expect(screen.getAllByRole("button", { name: /^Bad answer/ })).toHaveLength(1);
  });

  it("store correct on a thumbs-up, and withdraw it when the pressed thumb is pressed again", async () => {
    show();
    const user = userEvent.setup();
    await user.click(up());
    await waitFor(() => expect(up()).toHaveAttribute("aria-pressed", "true"));
    expect(submits).toEqual([{ org: "acme", run_id: RUN, label: "correct" }]);
    expect(down()).toHaveAttribute("aria-pressed", "false");
    // The pressed thumb is the confirmation.
    expect(toast).not.toHaveBeenCalled();

    await user.click(up());
    await waitFor(() => expect(up()).toHaveAttribute("aria-pressed", "false"));
    expect(submits[1]).toEqual({ org: "acme", run_id: RUN, label: "retracted" });
    expect(down()).toHaveAttribute("aria-pressed", "false");
    expect(toast).toHaveBeenLastCalledWith("Label removed.");
  });

  it("stay available while nothing can be asked, and both read Saving… while a label is sent", async () => {
    let answer!: (r: Response) => void;
    answers.push(() => new Promise<Response>((resolve) => (answer = resolve)));
    show([done()], "Pick how to go on with this conversation first.");
    expect(up()).not.toHaveAttribute("aria-disabled");
    expect(down()).not.toHaveAttribute("aria-disabled");
    await userEvent.setup().click(up());
    expect(submits).toEqual([{ org: "acme", run_id: RUN, label: "correct" }]);
    await waitFor(() => expect(up()).toHaveAccessibleDescription("Saving…"));
    expect(down()).toHaveAccessibleDescription("Saving…");
    expect(down()).toHaveAttribute("aria-disabled", "true");
    await act(async () => answer(stored("correct")()));
    await waitFor(() => expect(up()).not.toHaveAttribute("aria-disabled"));
    expect(up()).toHaveAttribute("aria-pressed", "true");
  });

  it("keep a label sent before Ask again off the new answer, whose run is another", async () => {
    const RUN2 = `assistant-${"2".repeat(32)}`;
    let answer!: (r: Response) => void;
    answers.push(() => new Promise<Response>((resolve) => (answer = resolve)));
    let stream!: ReadableStreamDefaultController<Uint8Array>;
    chats.push(
      () =>
        new Response(new ReadableStream<Uint8Array>({ start: (c) => void (stream = c) }), {
          status: 200,
          headers: { "Content-Type": "text/event-stream" },
        }),
    );
    show();
    const user = userEvent.setup();
    await user.click(up());
    await user.click(screen.getByRole("button", { name: "Ask again, answer 1" }));
    await waitFor(() => expect(turnOf().state).toBe("answering"));
    await act(async () => answer(stored("correct")()));
    expect(turnOf()).not.toHaveProperty("feedback");

    const event = (o: object) => stream.enqueue(enc.encode(`data: ${JSON.stringify(o)}\n\n`));
    await act(async () => {
      event({ choices: [{ delta: { content: "On Thursdays." } }] });
      event({ object: "loom.citations", id: RUN2, choices: [], citations: [], support: "none" });
      event({
        object: "loom.done",
        id: RUN2,
        completion: { run_id: RUN2, duration_ms: 900, feedback_recorded: true, feedback_note_chars: 500 },
      });
      stream.enqueue(enc.encode("data: [DONE]\n\n"));
      stream.close();
    });
    await waitFor(() => expect(turnOf().state).toBe("done"));
    expect(turnOf().completion?.runId).toBe(RUN2);
    expect(turnOf()).not.toHaveProperty("feedback");
    expect(up()).toHaveAttribute("aria-pressed", "false");
    expect(down()).toHaveAttribute("aria-pressed", "false");
    expect(submits).toEqual([{ org: "acme", run_id: RUN, label: "correct" }]);
  });

  it("show none on a conversation opened while chat is not set up, which keeps no label", () => {
    window.__LOOM_ASSISTANT = false;
    try {
      show();
      expect(screen.getByRole("button", { name: "Copy answer 1" })).toBeInTheDocument();
      expect(screen.queryByRole("button", { name: /^(Good|Bad) answer/ })).toBeNull();
    } finally {
      window.__LOOM_ASSISTANT = undefined;
    }
  });

  it("leave no axe violation on the answer's row", async () => {
    const { container } = show();
    expect(await axeViolations(container)).toEqual([]);
  });
});

describe("a thumbs-down", () => {
  it("stores unsure first, then opens the dialog over it", async () => {
    steward = (target) =>
      json(
        target.target_kind === "namespace"
          ? { found: true, item: { target_kind: "namespace", target_key: "", steward: "group:billing" } }
          : { found: false },
      );
    show();
    await thumbsDown();
    expect(submits).toEqual([{ org: "acme", run_id: RUN, label: "unsure" }]);
    // Behind the dialog, which hides the page from assistive technology.
    expect(screen.getByRole("button", { name: "Bad answer, answer 1", hidden: true })).toHaveAttribute(
      "aria-pressed",
      "true",
    );
    expect(toast).not.toHaveBeenCalled();
    const box = screen.getByRole("dialog");
    expect(box).toHaveAccessibleDescription("Your thumbs-down is saved. Say what was wrong, or close.");
    const group = within(box).getByRole("radiogroup", { name: "Your label" });
    expect(
      within(group)
        .getAllByRole("radio")
        .map((r) => r.getAttribute("aria-label")),
    ).toEqual(["Wrong", "Partly correct"]);
    expect(within(group).queryByRole("radio", { checked: true })).toBeNull();
    expect(note()).toHaveValue("");
    expect(within(box).getByText("0 / 500")).toBeInTheDocument();
    const help = within(box).getByRole("link", { name: "How answer feedback is used (opens in a new tab)" });
    expect(help).toHaveAttribute("href", HELP);
    expect(help).toHaveAttribute("target", "_blank");
    expect(await within(box).findByText(`Maintained by group billing. ${TO_ADMINS}`)).toBeInTheDocument();
    expect(within(box).getByRole("button", { name: "Cancel" })).toBeInTheDocument();
    expect(send()).toBeInTheDocument();
    expect(within(box).queryByRole("button", { name: "Remove my label" })).toBeNull();
    expect(within(box).getByRole("button", { name: "Close" })).toBeInTheDocument();
    expect(await axeViolations(box)).toEqual([]);
  });

  it("sends Wrong with a note in place of unsure, and says how many cited items it flagged", async () => {
    answers.push(stored("unsure"), stored("wrong", 2));
    show();
    const user = await thumbsDown();
    await user.click(screen.getByRole("radio", { name: "Wrong" }));
    await user.type(note(), "  The cutoff moved to Thursday. ");
    await user.click(send());
    await waitFor(() => expect(screen.queryByRole("dialog")).not.toBeInTheDocument());
    expect(submits[1]).toEqual({ org: "acme", run_id: RUN, label: "wrong", note: "The cutoff moved to Thursday." });
    expect(down()).toHaveAttribute("aria-pressed", "true");
    expect(toast).toHaveBeenCalledWith("Sent. 2 cited items flagged for review.");
    // The focus goes back to the thumb that opened the dialog.
    await waitFor(() => expect(down()).toHaveFocus());
  });

  it("sends nothing more when the dialog closes: unsure stays", async () => {
    show();
    const user = await thumbsDown();
    await user.keyboard("{Escape}");
    await waitFor(() => expect(screen.queryByRole("dialog")).not.toBeInTheDocument());
    await thumbsDownAgainCancel(user);
    expect(submits).toEqual([{ org: "acme", run_id: RUN, label: "unsure" }]);
    expect(turnOf().feedback).toBe("unsure");
  });

  it("sends a note with no choice as unsure, and asks for one or the other first", async () => {
    show();
    const user = await thumbsDown();
    expect(send()).toHaveAttribute("aria-disabled", "true");
    expect(send()).toHaveAccessibleDescription("Choose a label or write a note.");
    await user.click(send());
    expect(submits).toHaveLength(1);
    await user.type(note(), "It skipped the holiday rule.");
    expect(send()).not.toHaveAttribute("aria-disabled");
    await user.click(send());
    await waitFor(() => expect(screen.queryByRole("dialog")).not.toBeInTheDocument());
    expect(submits[1]).toEqual({ org: "acme", run_id: RUN, label: "unsure", note: "It skipped the holiday rule." });
    expect(toast).toHaveBeenCalledWith("Sent.");
  });

  it("opens no dialog when unsure is not stored, and says why with the request id", async () => {
    answers.push(refusal(500, { code: "INTERNAL_ERROR", message: "boom" }));
    show();
    await userEvent.setup().click(down());
    await waitFor(() => expect(toastError).toHaveBeenCalledTimes(1));
    const [context, error] = vi.mocked(toastError).mock.calls[0];
    expect(context).toBe("Not recorded");
    expect(error).toBeInstanceOf(ApiError);
    expect((error as ApiError).requestId).toBe("req-7");
    expect(screen.queryByRole("dialog")).toBeNull();
    expect(down()).toHaveAttribute("aria-pressed", "false");
    expect(turnOf().feedback).toBeUndefined();
  });

  it("says a refusal and a missing op in the server's words, and a run no longer held in its own", async () => {
    answers.push(
      refusal(403, { code: "AUTH_INSUFFICIENT", message: "the directory ties this token to two accounts" }),
      refusal(404, { code: "UNKNOWN_OP", message: "no operation assistant.feedback.submit" }),
      refusal(404, { code: "RESOURCE_NOT_FOUND", message: "answer run was not found" }),
    );
    show();
    const user = userEvent.setup();
    for (let i = 1; i <= 3; i++) {
      await user.click(up());
      await waitFor(() => expect(submits).toHaveLength(i));
      await waitFor(() => expect(up()).not.toHaveAttribute("aria-disabled"));
    }
    expect(vi.mocked(toastError).mock.calls.map(([c, e]) => [c, (e as ApiError).code])).toEqual([
      ["Not recorded", "AUTH_INSUFFICIENT"],
      ["Not recorded", "UNKNOWN_OP"],
    ]);
    expect(toastErrorLine).toHaveBeenCalledTimes(1);
    expect(vi.mocked(toastErrorLine).mock.calls[0][0]).toBe("This answer can't take feedback.");
    expect(up()).toHaveAttribute("aria-pressed", "false");
  });
});

/** Opens the dialog over the stored label and closes it with Cancel. */
async function thumbsDownAgainCancel(user: ReturnType<typeof userEvent.setup>) {
  await user.click(down());
  await dialog();
  await user.click(screen.getByRole("button", { name: "Cancel" }));
  await waitFor(() => expect(screen.queryByRole("dialog")).not.toBeInTheDocument());
}

describe("the pressed thumbs-down", () => {
  it("reopens the dialog on the stored label without sending, and Remove my label withdraws it", async () => {
    answers.push(stored("unsure"), stored("wrong"));
    show();
    const user = await thumbsDown();
    await user.click(screen.getByRole("radio", { name: "Wrong" }));
    await user.type(note(), "The cutoff moved.");
    await user.click(send());
    await waitFor(() => expect(screen.queryByRole("dialog")).not.toBeInTheDocument());
    expect(submits).toHaveLength(2);

    await thumbsDownAgainCancel(user);
    expect(submits).toHaveLength(2);

    await user.click(down());
    const box = await dialog();
    expect(submits).toHaveLength(2);
    expect(box).toHaveAccessibleDescription(
      "You sent feedback on this answer. Sending again replaces your earlier label and note.",
    );
    expect(within(box).getByRole("radio", { name: "Wrong" })).toBeChecked();
    // The note is never kept: the field starts empty.
    expect(note()).toHaveValue("");
    expect(await axeViolations(box)).toEqual([]);
    await user.click(within(box).getByRole("button", { name: "Remove my label" }));
    await waitFor(() => expect(screen.queryByRole("dialog")).not.toBeInTheDocument());
    expect(submits[2]).toEqual({ org: "acme", run_id: RUN, label: "retracted" });
    expect(up()).toHaveAttribute("aria-pressed", "false");
    expect(down()).toHaveAttribute("aria-pressed", "false");
    expect(toast).toHaveBeenLastCalledWith("Label removed.");
  });
});

describe("the note", () => {
  it("lowers its bound to the server's on a refusal for its length, keeping the text and saying it on the field", async () => {
    show();
    const user = await thumbsDown();
    answers.push(refusal(422, { code: "VALIDATION_FAILED", message: "too long", reason: "note_too_long", limit: 400 }));
    await user.click(note());
    await user.paste("x".repeat(450));
    expect(screen.getByText("450 / 500")).toBeInTheDocument();
    await user.click(send());
    await waitFor(() => expect(screen.getByText("450 / 400, 50 over")).toBeInTheDocument());
    expect(screen.getByRole("dialog")).toBeInTheDocument();
    expect(note()).toHaveValue("x".repeat(450));
    expect(screen.getByText("450 / 400, 50 over")).toHaveClass("text-danger");
    expect(note()).toHaveAttribute("aria-invalid", "true");
    expect(note()).toHaveAccessibleDescription("A note is at most 400 characters.");
    expect(send()).toHaveAccessibleDescription("A note is at most 400 characters.");
    expect(toast).not.toHaveBeenCalled();
    expect(toastError).not.toHaveBeenCalled();
    await user.click(send());
    expect(submits).toHaveLength(2);
  });

  it("says the server takes no notes when its bound drops to 0, and then needs a choice", async () => {
    show();
    const user = await thumbsDown();
    answers.push(refusal(422, { code: "VALIDATION_FAILED", message: "too long", reason: "note_too_long", limit: 0 }));
    expect(await screen.findByText(TO_ADMINS)).toBeInTheDocument();
    await user.type(note(), "Thursday.");
    await user.click(send());
    const words = "This server no longer takes notes. Clear the note and send your label.";
    await waitFor(() => expect(note()).toHaveAccessibleDescription(words));
    expect(screen.queryByText(/ \/ /)).toBeNull();
    expect(screen.queryByText(/at most 0/)).toBeNull();
    // No note can be sent now, so the dialog no longer says where one goes.
    expect(screen.queryByText(TO_ADMINS, { exact: false })).toBeNull();
    expect(send()).toHaveAccessibleDescription(words);
    await user.clear(note());
    expect(send()).toHaveAccessibleDescription("Choose a label.");
    await user.click(screen.getByRole("radio", { name: "Wrong" }));
    await user.click(send());
    await waitFor(() => expect(screen.queryByRole("dialog")).not.toBeInTheDocument());
    expect(submits[2]).toEqual({ org: "acme", run_id: RUN, label: "wrong" });
  });

  it("has no field where the answer took no note, so Send needs a choice", async () => {
    show([done({ completion: ran({ feedbackNoteChars: 0 }) })]);
    const user = await thumbsDown();
    expect(screen.queryByLabelText("What should it have said? (optional)")).toBeNull();
    expect(send()).toHaveAccessibleDescription("Choose a label.");
    expect(screen.queryByText(TO_ADMINS, { exact: false })).toBeNull();
    await user.click(screen.getByRole("radio", { name: "Partly correct" }));
    expect(send()).not.toHaveAttribute("aria-disabled");
  });

  it("is counted aloud only near its bound, and a pasted note past it is kept whole", async () => {
    show([done({ completion: ran({ feedbackNoteChars: 100 }) })]);
    const user = await thumbsDown();
    const live = screen.getByRole("dialog").querySelector('[aria-live="polite"]') as HTMLElement;
    expect(live).toBeEmptyDOMElement();
    await user.click(note());
    await user.paste("x".repeat(89));
    expect(live).toBeEmptyDOMElement();
    await user.paste("x");
    expect(live).toHaveTextContent("10 characters left");
    await user.paste("y".repeat(15));
    expect(note()).toHaveValue(`${"x".repeat(90)}${"y".repeat(15)}`);
    expect(live).toHaveTextContent("5 characters over");
    expect(screen.getByText("105 / 100, 5 over")).toHaveClass("text-danger");
    expect(send()).toHaveAttribute("aria-disabled", "true");
  });

  it("is never kept in the browser; the label is, until it is withdrawn", async () => {
    answers.push(stored("unsure"), stored("partly_correct"));
    show();
    const user = await thumbsDown();
    await user.click(screen.getByRole("radio", { name: "Partly correct" }));
    await user.type(note(), "Only the weekly cadence held.");
    await user.click(send());
    await waitFor(() => expect(screen.queryByRole("dialog")).not.toBeInTheDocument());
    const raw = localStorage.getItem("loom_assistant_c_c1") ?? "";
    expect(raw).not.toContain("weekly cadence");
    expect(readConversation("c1", alice)?.turns[0].feedback).toBe("partly_correct");

    await user.click(down());
    await user.click(within(await dialog()).getByRole("button", { name: "Remove my label" }));
    await waitFor(() => expect(screen.queryByRole("dialog")).not.toBeInTheDocument());
    expect(readConversation("c1", alice)?.turns[0]).not.toHaveProperty("feedback");
  });
});

describe("the owner line", () => {
  it("names the cited document's steward", async () => {
    steward = (target) =>
      json(
        target.target_kind === "document"
          ? {
              found: true,
              item: { target_kind: "document", target_key: target.target_key, steward: "ada@example.com" },
            }
          : { found: false },
      );
    show([
      done({
        citations: [
          { kind: "doc", text: "[doc:x]", verified: false, reason: "not read", ref: "https://example.com/old" },
          { kind: "doc", text: "[doc:y]", verified: true, reason: "", ref: "https://example.com/billing" },
        ],
      }),
    ]);
    await thumbsDown();
    expect(await screen.findByText(`Maintained by ada@example.com. ${TO_ADMINS}`)).toBeInTheDocument();
  });

  it("reads a document cited from another namespace in that namespace", async () => {
    const reads: Array<Record<string, unknown>> = [];
    steward = (target) => {
      reads.push(target);
      if (target.target_kind === "namespace") return json({ found: false });
      // The home namespace holds a document at the same address, maintained by someone else.
      const account = target.namespace === "ops" ? "ada@example.com" : "bob@example.com";
      return json({
        found: true,
        item: { target_kind: "document", target_key: target.target_key, responsible: account },
      });
    };
    show([
      done({
        citations: [
          {
            kind: "doc",
            text: "[doc:y]",
            verified: true,
            reason: "",
            ref: "https://example.com/runbook",
            namespace: "ops",
          },
        ],
      }),
    ]);
    await thumbsDown();
    expect(await screen.findByText(`Maintained by ada@example.com. ${TO_ADMINS}`)).toBeInTheDocument();
    expect(reads).toEqual([
      { org: "acme", namespace: "ops", target_kind: "document", target_key: "https://example.com/runbook" },
    ]);
  });

  it("names a steward an erasure removed as a removed account", async () => {
    steward = (target) =>
      json(
        target.target_kind === "namespace"
          ? { found: true, item: { target_kind: "namespace", target_key: "", steward: "<erased>" } }
          : { found: false },
      );
    show();
    await thumbsDown();
    expect(await screen.findByText(`Maintained by a removed account. ${TO_ADMINS}`)).toBeInTheDocument();
  });

  it("says only where a note goes when the read fails, and never holds Send", async () => {
    steward = () => json({ detail: { code: "INTERNAL_ERROR", message: "boom" } }, 500);
    show();
    const user = await thumbsDown();
    expect(await screen.findByText(TO_ADMINS)).toBeInTheDocument();
    await user.click(screen.getByRole("radio", { name: "Wrong" }));
    expect(send()).not.toHaveAttribute("aria-disabled");
  });

  it("gives up a read that never answers after a second and a half", async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true });
    let aborted = false;
    steward = (_target, signal) =>
      new Promise<Response>((_, reject) =>
        signal?.addEventListener("abort", () => {
          aborted = true;
          reject(new DOMException("aborted", "AbortError"));
        }),
      );
    show();
    await thumbsDown();
    expect(screen.getByText(TO_ADMINS)).toBeInTheDocument();
    act(() => vi.advanceTimersByTime(1500));
    expect(aborted).toBe(true);
    expect(screen.getByText(TO_ADMINS)).toBeInTheDocument();
  });
});
