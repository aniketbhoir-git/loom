import { act, cleanup, render, screen, waitFor, within } from "../../test/rtl";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { MyNamespaceEntry, WhoAmI } from "../../api";
import {
  closeAnswerFeedback,
  listAnswerFeedback,
  type AnswerFeedbackItem,
  type AnswerLabelItem,
} from "../../api/answerFeedback";
import { toastError } from "../../components/Toast";
import { ApiError } from "../../lib/errors";
import { resetNamespaceRoleCache } from "../../lib/namespaceRole";
import { useStore } from "../../lib/state";
import { axeViolations } from "../../test/axe";
import { AnswerLabels, CLOSE_WITHHELD, UPGRADE, WITHHELD } from "./AnswerLabels";

vi.mock("../../api/answerFeedback", async (importOriginal) => ({
  ...(await importOriginal<typeof import("../../api/answerFeedback")>()),
  listAnswerFeedback: vi.fn(),
  closeAnswerFeedback: vi.fn(),
}));
vi.mock("../../components/Toast", async (importOriginal) => ({
  ...(await importOriginal<typeof import("../../components/Toast")>()),
  toastError: vi.fn(),
}));
vi.mock("../../api", async (importOriginal) => ({
  ...(await importOriginal<typeof import("../../api")>()),
  listMine: vi.fn(async () => []),
}));

const RUN = `assistant-${"a".repeat(32)}`;
const OTHER = `assistant-${"b".repeat(32)}`;
const NOTE = "The refund window is 14 days for annual plans.";

const person: WhoAmI = {
  authenticated: true,
  subject: "lead@example.com",
  org: "acme",
  roles: ["USER"],
  namespaces: ["team"],
};
const admin: MyNamespaceEntry = {
  namespace: "team",
  role: "admin",
  status: "active",
  visibility: "private",
  description: "",
  joined_at: null,
  is_new: false,
};

const label = (over: Partial<AnswerLabelItem> = {}): AnswerLabelItem => ({
  label: "wrong",
  labeler: "ada@example.com",
  labeler_kind: "person",
  recorded_at: "2026-12-20T10:00:00Z",
  fingerprint: "",
  note: NOTE,
  note_withheld: false,
  closed: false,
  waiting: true,
  ...over,
});
const answer = (over: Partial<AnswerFeedbackItem> = {}): AnswerFeedbackItem => ({
  run_id: RUN,
  answered_at: "2026-12-20T09:59:00Z",
  effective: { label: "wrong", labeler_kind: "person" },
  labels: [label()],
  cited_items: [{ kind: "document", namespace: "team", key: "kb://acme/refunds.md", version: 4 }],
  cited_hidden: 0,
  namespaces_read_count: 1,
  ...over,
});
const lastAsk = () => vi.mocked(listAnswerFeedback).mock.calls.at(-1)?.[0];
const draw = (props: Partial<Parameters<typeof AnswerLabels>[0]> = {}) =>
  render(<AnswerLabels org="acme" namespace="team" run={null} waiting={1} onDropRun={() => {}} {...props} />);

beforeEach(() => {
  resetNamespaceRoleCache();
  vi.mocked(listAnswerFeedback).mockReset();
  vi.mocked(closeAnswerFeedback).mockReset();
  vi.mocked(toastError).mockReset();
  vi.mocked(listAnswerFeedback).mockResolvedValue({ items: [answer()], next_cursor: "" });
  act(() => {
    useStore.setState({
      identity: { org: "acme", namespace: "team", agent: "loom-ui" },
      whoami: person,
      myNamespaces: [admin],
    });
  });
});
afterEach(() => {
  cleanup();
  useStore.setState({ whoami: null, myNamespaces: null });
});

describe("the Answers view", () => {
  // Fails when Waiting does not ask for the open reports alone with their notes, or a waiting
  // label does not show its note and Close.
  it("opens on the waiting answers with each note and Close", async () => {
    const { container } = draw();
    const table = await screen.findByRole("table", { name: "Answer labels" });
    expect(lastAsk()).toEqual({ org: "acme", namespace: "team", include_notes: true, limit: 50, open_only: true });
    expect(within(table).getByText(NOTE)).toBeTruthy();
    expect(within(table).getByRole("button", { name: "Close report from ada@example.com" })).toBeTruthy();
    expect(await axeViolations(container)).toEqual([]);
  });

  // Fails when a count that lands after the view opened, as on a reload, leaves it on All
  // answers while reports wait, or overrides the person's own choice.
  it("opens Waiting when the count lands after the view, unless the person chose", async () => {
    const view = draw({ waiting: null });
    await screen.findByRole("table", { name: "Answer labels" });
    expect(lastAsk()).not.toHaveProperty("open_only");
    view.rerender(<AnswerLabels org="acme" namespace="team" run={null} waiting={2} onDropRun={() => {}} />);
    await waitFor(() => expect(lastAsk()).toMatchObject({ open_only: true }));
    cleanup();
    const chosen = draw({ waiting: null });
    await screen.findByRole("table", { name: "Answer labels" });
    await userEvent.click(screen.getByRole("radio", { name: "Waiting" }));
    await waitFor(() => expect(lastAsk()).toMatchObject({ open_only: true }));
    await userEvent.click(screen.getByRole("radio", { name: "All answers" }));
    await waitFor(() => expect(lastAsk()).not.toHaveProperty("open_only"));
    const reads = vi.mocked(listAnswerFeedback).mock.calls.length;
    chosen.rerender(<AnswerLabels org="acme" namespace="team" run={null} waiting={2} onDropRun={() => {}} />);
    expect(screen.getByRole("radio", { name: "All answers" })).toBeChecked();
    expect(vi.mocked(listAnswerFeedback).mock.calls.length).toBe(reads);
  });

  // Fails when All answers keeps `open_only`, the filters are not sent, Waiting sends a filter
  // it does not show, or All answers does not send them again on the way back.
  it("lists every answer under All answers with the label filters", async () => {
    draw({ waiting: 0 });
    await screen.findByRole("table", { name: "Answer labels" });
    expect(lastAsk()).not.toHaveProperty("open_only");
    await userEvent.click(screen.getByRole("button", { name: "Partly correct" }));
    await waitFor(() => expect(lastAsk()).toMatchObject({ labels: ["partly_correct"] }));
    expect(lastAsk()).not.toHaveProperty("open_only");
    await userEvent.click(screen.getByRole("radio", { name: "Waiting" }));
    await waitFor(() => expect(lastAsk()).toMatchObject({ open_only: true }));
    expect(lastAsk()).not.toHaveProperty("labels");
    expect(screen.queryByRole("button", { name: "Partly correct" })).toBeNull();
    await userEvent.click(screen.getByRole("radio", { name: "All answers" }));
    await waitFor(() => expect(lastAsk()).toMatchObject({ labels: ["partly_correct"] }));
    expect(lastAsk()).not.toHaveProperty("open_only");
  });

  // Fails when Close sends another run or labeler, or the list is not read again after it.
  it("closes a waiting label and reads the list again", async () => {
    vi.mocked(closeAnswerFeedback).mockResolvedValue({ closed: true });
    draw();
    const close = await screen.findByRole("button", { name: "Close report from ada@example.com" });
    const reads = vi.mocked(listAnswerFeedback).mock.calls.length;
    await userEvent.click(close);
    expect(closeAnswerFeedback).toHaveBeenCalledWith({ org: "acme", run_id: RUN, labeler: "ada@example.com" });
    await waitFor(() => expect(vi.mocked(listAnswerFeedback).mock.calls.length).toBe(reads + 1));
  });

  // Fails when a refused Close is silent.
  it("says a Close failed", async () => {
    const refusal = new ApiError({ status: 503, code: "OVERLOADED", message: "busy" });
    vi.mocked(closeAnswerFeedback).mockRejectedValue(refusal);
    draw();
    await userEvent.click(await screen.findByRole("button", { name: "Close report from ada@example.com" }));
    await waitFor(() => expect(toastError).toHaveBeenCalledWith("Not closed", refusal));
  });

  // Fails when a withheld note offers a Close the server refuses, or says nothing of why.
  it("keeps Close unavailable on a note it does not show", async () => {
    vi.mocked(listAnswerFeedback).mockResolvedValue({
      items: [answer({ labels: [label({ note: "", note_withheld: true })] })],
      next_cursor: "",
    });
    draw();
    const close = await screen.findByRole("button", { name: "Close report from ada@example.com" });
    expect(close.getAttribute("aria-disabled")).toBe("true");
    expect(screen.getByText(WITHHELD)).toBeTruthy();
    expect(screen.getAllByText(CLOSE_WITHHELD).length).toBeGreaterThan(0);
    await userEvent.click(close);
    expect(closeAnswerFeedback).not.toHaveBeenCalled();
  });

  // Fails when a cited item after a person's wrong is not linked to its reports, where its
  // draft was filed, or one without it offers no report.
  it("links a cited item to its reports after a person's wrong, and offers a report otherwise", async () => {
    const navigate = vi.fn();
    act(() => useStore.setState({ navigate }));
    vi.mocked(listAnswerFeedback).mockResolvedValue({
      items: [
        answer(),
        answer({
          run_id: OTHER,
          effective: { label: "unsure", labeler_kind: "person" },
          labels: [label({ label: "unsure" })],
          cited_items: [{ kind: "memory", namespace: "team", key: "refunds/window", version: 3 }],
          cited_hidden: 2,
        }),
      ],
      next_cursor: "",
    });
    draw();
    await userEvent.click(await screen.findByRole("button", { name: "Open its reports: kb://acme/refunds.md" }));
    expect(navigate).toHaveBeenCalledWith("admin:review_queue", {
      query: { tab: "reports", key: "kb://acme/refunds.md" },
      namespace: "team",
    });
    expect(screen.getByRole("button", { name: "Report a problem…: refunds/window" })).toBeTruthy();
    expect(screen.getByText("and 2 in namespaces you can't read")).toBeTruthy();
  });

  // Fails when a cited memory opens anywhere but in the namespace that holds it.
  it("opens a cited memory in its namespace", async () => {
    const inspect = vi.fn();
    act(() => useStore.setState({ inspect }));
    vi.mocked(listAnswerFeedback).mockResolvedValue({
      items: [answer({ cited_items: [{ kind: "memory", namespace: "policies", key: "refunds/window", version: 3 }] })],
      next_cursor: "",
    });
    draw();
    await userEvent.click(await screen.findByRole("button", { name: "refunds/window" }));
    expect(inspect).toHaveBeenCalledWith("refunds/window", { agent: "*", namespace: "policies" });
  });

  // Fails when a run a link names while the view is open keeps Waiting, a label chip or the
  // labeler in force, any of which can hide the linked answer.
  it("drops the filters in force when a link names a run", async () => {
    const view = draw({ waiting: 0 });
    await screen.findByRole("table", { name: "Answer labels" });
    await userEvent.click(screen.getByRole("button", { name: "Wrong" }));
    await userEvent.click(screen.getAllByRole("button", { name: "Labeler" })[0]);
    await userEvent.click((await screen.findAllByText("Automation")).at(-1)!);
    await waitFor(() => expect(lastAsk()).toMatchObject({ labels: ["wrong"], labeler_kind: "automation" }));
    await userEvent.click(screen.getByRole("radio", { name: "Waiting" }));
    await waitFor(() =>
      expect(lastAsk()).toEqual({ org: "acme", namespace: "team", include_notes: true, limit: 50, open_only: true }),
    );
    vi.mocked(listAnswerFeedback).mockResolvedValue({
      items: [
        answer({
          effective: { label: "partly_correct", labeler_kind: "person" },
          labels: [label({ label: "partly_correct" })],
        }),
      ],
      next_cursor: "",
    });
    view.rerender(<AnswerLabels org="acme" namespace="team" run={RUN} waiting={0} onDropRun={() => {}} />);
    await waitFor(() =>
      expect(lastAsk()).toEqual({ org: "acme", namespace: "team", include_notes: true, limit: 50, run_id: RUN }),
    );
    expect(screen.getByRole("radio", { name: "All answers" })).toBeChecked();
    expect(screen.getByRole("button", { name: "Wrong" })).toHaveAttribute("aria-pressed", "false");
    const table = await screen.findByRole("table", { name: "Answer labels" });
    await waitFor(() => expect(within(table).getAllByText("Partly correct").length).toBeGreaterThan(0));
  });

  // Fails when a linked answer keeps Waiting or the filters in force, or its chip does not
  // drop it.
  it("shows a linked answer under All answers, and its chip drops it", async () => {
    const onDropRun = vi.fn();
    draw({ run: RUN, onDropRun });
    await screen.findByRole("table", { name: "Answer labels" });
    expect(lastAsk()).toEqual({ org: "acme", namespace: "team", include_notes: true, limit: 50, run_id: RUN });
    await userEvent.click(screen.getByRole("button", { name: "Remove the answer filter" }));
    expect(onDropRun).toHaveBeenCalled();
  });

  // Fails when the next page is not asked with the cursor, its rows replace the first,
  // Load more drops the focus while it reads, or the last page leaves the focus on the page
  // and not on the first row it added.
  it("loads the next page after the first, and hands the focus to its first row", async () => {
    let answerPage: (page: { items: AnswerFeedbackItem[]; next_cursor: string }) => void = () => {};
    vi.mocked(listAnswerFeedback)
      .mockResolvedValueOnce({ items: [answer()], next_cursor: "c-1" })
      .mockReturnValueOnce(new Promise((resolve) => (answerPage = resolve)));
    const { container } = draw();
    const more = await screen.findByRole("button", { name: "Load more" });
    await userEvent.click(more);
    expect(more).toHaveFocus();
    expect(lastAsk()).toMatchObject({ cursor: "c-1", open_only: true });
    await act(async () => answerPage({ items: [answer({ run_id: OTHER })], next_cursor: "" }));
    await waitFor(() => expect(screen.getAllByText(OTHER).length).toBeGreaterThan(0));
    expect(screen.getByText(RUN)).toBeTruthy();
    expect(screen.queryByRole("button", { name: "Load more" })).toBeNull();
    expect(container.querySelector(`[data-answer-run="${OTHER}"]`)).toHaveFocus();
  });

  // Fails when a failed read shows no error, or Retry does not read again.
  it("says a read failed, and Retry reads again", async () => {
    vi.mocked(listAnswerFeedback).mockRejectedValueOnce(
      new ApiError({ status: 500, code: "INTERNAL", message: "the read failed" }),
    );
    draw();
    expect(await screen.findByText("Couldn't load answer labels")).toBeTruthy();
    await userEvent.click(screen.getByRole("button", { name: "Retry" }));
    expect(await screen.findByRole("table", { name: "Answer labels" })).toBeTruthy();
    expect(listAnswerFeedback).toHaveBeenCalledTimes(2);
  });

  // Fails when a server that does not serve the list shows an error in place of the upgrade line.
  it("says answer labels wait for the upgrade on a server without them", async () => {
    vi.mocked(listAnswerFeedback).mockRejectedValue(
      new ApiError({ status: 404, code: "UNKNOWN_OP", message: "unknown op" }),
    );
    draw();
    expect(await screen.findByText(UPGRADE)).toBeTruthy();
  });

  // Fails when an empty page says nothing, or says the wrong thing for its filter.
  it("says what an empty page means", async () => {
    vi.mocked(listAnswerFeedback).mockResolvedValue({ items: [], next_cursor: "" });
    draw();
    expect(await screen.findByText("No answer reports wait.")).toBeTruthy();
    cleanup();
    draw({ run: RUN });
    expect(await screen.findByText("This answer has no label.")).toBeTruthy();
  });
});
