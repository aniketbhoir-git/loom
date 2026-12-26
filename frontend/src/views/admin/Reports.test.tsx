import { act, cleanup, render, screen, waitFor, within } from "../../test/rtl";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { MyNamespaceEntry, WhoAmI } from "../../api";
import { listAnswerFeedback } from "../../api/answerFeedback";
import { getReport, listReports, type ReportDetail, type ReportList, type ReportRow } from "../../api/reports";
import { ApiError } from "../../lib/errors";
import { resetNamespaceRoleCache } from "../../lib/namespaceRole";
import { useStore } from "../../lib/state";
import { axeViolations } from "../../test/axe";
import { ReportsPanel } from "./Reports";

vi.mock("../../api/reports", () => ({
  listReports: vi.fn(),
  foldReports: vi.fn(),
  getReport: vi.fn(),
  submitReport: vi.fn(),
}));
// The Answers view lists the labelled answers: none.
vi.mock("../../api/answerFeedback", async (importOriginal) => ({
  ...(await importOriginal<typeof import("../../api/answerFeedback")>()),
  listAnswerFeedback: vi.fn(async () => ({ items: [], next_cursor: "" })),
}));
// The opened report lists its corrections: none.
vi.mock("../../api/corrections", () => ({ listCorrections: vi.fn(async () => ({ items: [] })) }));
vi.mock("../../api", async (importOriginal) => ({
  ...(await importOriginal<typeof import("../../api")>()),
  listMine: vi.fn(async () => []),
}));

// The cases that draw the most reports the server answers render fifty table rows and more
// in jsdom: about 3 s alone, past the 5 s default under a full parallel run on a loaded host.
vi.setConfig({ testTimeout: 15_000 });

const QUEUE = "/admin/review_queue";
const TAB = `${QUEUE}?tab=reports`;
const query = (key: string) => new URLSearchParams(window.location.search).get(key);
const identity = { org: "acme", namespace: "team", agent: "loom-ui" };
const SCOPE = { org: "acme", namespace: "team" };
const OPEN = ["open", "taken", "needs_evidence"];
const ROLE_LOADING = "Your role on this namespace is still loading.";
const UPGRADE = "This filter is not available until the upgrade finishes";
const TIED = "the directory ties the token to two accounts; the record needs one person";
const CUT = "Showing the 200 changed most recently; narrow the filters to see the rest";

const person: WhoAmI = {
  authenticated: true,
  subject: "o@example.com",
  org: "acme",
  roles: ["USER"],
  namespaces: ["team"],
};
const member = (role: MyNamespaceEntry["role"], over: Partial<MyNamespaceEntry> = {}): MyNamespaceEntry => ({
  namespace: "team",
  role,
  status: "active",
  visibility: "private",
  description: "",
  joined_at: null,
  is_new: false,
  ...over,
});
type Caller = "admin" | "writer" | "viewer" | "decided by the server" | "unread";
/** The caller the panel reads as. The server decides for a token scoped per namespace whose
 *  only row there is its creator's: the dashboard sees a role it cannot trust as the most. */
function seed(caller: Caller) {
  const scoped = caller === "decided by the server";
  const rows = caller === "unread" ? null : [scoped ? member("writer", { inherited: true }) : member(caller)];
  act(() => {
    useStore.setState({
      identity,
      whoami: scoped ? { ...person, roles: [] } : person,
      myNamespaces: rows,
      inspectedMemoryKey: null,
    });
  });
}

const row = (id: string, over: Partial<ReportRow> = {}): ReportRow => ({
  report_id: id,
  version: 1,
  kind: "incorrect",
  state: "open",
  target_kind: "memory",
  target_key: `key-of-${id}`,
  target_version_text: "1765000000000000123",
  reporter: "ana@example.com",
  assignee: "",
  created_at: "2026-11-02T10:00:00Z",
  updated_at: "2026-11-03T10:00:00Z",
  ...over,
});
const LIST: ReportList = {
  reports: [row("rep-1"), row("rep-2", { state: "needs_evidence", kind: "outdated", assignee: "lead@example.com" })],
  truncated: false,
};
const detail = (id: string): ReportDetail => ({ ...row(id), problem: "The window is 14 days.", target_readable: true });
const refused = (status: number, code: string, message: string) => new ApiError({ status, code, message });
const lastAsk = () => vi.mocked(listReports).mock.calls.at(-1)?.[1];
const table = () => screen.findByRole("table", { name: "Reports" });
const chip = (name: string) => screen.getByRole("button", { name });
/** The words of a row's Item cell: its open button, the third cell's content. */
const item = (tr: HTMLElement) => within(within(tr).getAllByRole("cell")[2]).getByRole("button").textContent;

/** The Review queue's counts, with `n` answer reports waiting. */
function answerReportsWait(n: number) {
  act(() => {
    useStore.setState({
      reviewWork: {
        "acme/team": { counts: { answer_report: { n, capped: false, settleRole: "admin" } }, hidden: [], unknown: [] },
      },
    });
  });
}
const ANSWERS_AT_X = `${QUEUE}?tab=reports&reports_view=answers&answer_run=x`;
const views = () => screen.findByRole("group", { name: "Reports view" });
const pressed = async (name: string) =>
  expect(within(await views()).getByRole("button", { name })).toHaveAttribute("aria-pressed", "true");
const lastAnswersAsk = () => vi.mocked(listAnswerFeedback).mock.calls.at(-1)?.[0];

beforeEach(() => {
  window.history.replaceState(null, "", TAB);
  resetNamespaceRoleCache();
  vi.mocked(listAnswerFeedback).mockClear();
  vi.mocked(listReports).mockReset();
  vi.mocked(getReport).mockReset();
  vi.mocked(listReports).mockResolvedValue(LIST);
  vi.mocked(getReport).mockImplementation(async (_id, reportId) => ({ found: true, report: detail(reportId) }));
});
afterEach(() => {
  cleanup();
  useStore.setState({ whoami: null, myNamespaces: null, inspectedMemoryKey: null, reviewWork: {} });
});

describe("the Reports tab", () => {
  it("offers viewers their history and explains who can file a report", async () => {
    seed("viewer");
    vi.mocked(listReports).mockResolvedValue({ reports: [] });
    render(<ReportsPanel />);
    const check = () => {
      expect(screen.queryByText(/Report a problem/)).toBeNull();
      const file = screen.getByRole("button", { name: /Report missing knowledge/ });
      expect(file).toHaveAttribute("aria-disabled", "true");
      expect(file).toHaveAccessibleDescription(/Needs writer/);
      expect(screen.queryByRole("button", { name: /Open (Memories|Documents)/ })).toBeNull();
      expect(screen.getByText(/writer access/)).toBeVisible();
    };
    await screen.findByText("No open reports");
    check();
    await userEvent.click(screen.getByRole("button", { name: /Report missing knowledge/ }));
    expect(screen.queryByRole("dialog")).toBeNull();
    await userEvent.click(chip("Show all reports"));
    await screen.findByText("You haven’t filed any reports");
    check();
  });

  it("distinguishes no open reports from no reports across all states", async () => {
    seed("admin");
    vi.mocked(listReports).mockResolvedValue({ reports: [] });
    render(<ReportsPanel />);
    await userEvent.click(await screen.findByRole("button", { name: "Show all reports" }));
    expect(await screen.findByText("No reports")).toBeVisible();
    expect(lastAsk()?.states).toEqual(expect.arrayContaining(["resolved", "dismissed", ...OPEN]));
    expect(screen.queryByText(/match the filters/)).toBeNull();
    await userEvent.click(screen.getByRole("button", { name: "Open Memories" }));
    expect(useStore.getState().view).toBe("memories");
  });

  // Fails when the first read does not send the three open states and the limit of 200, or
  // a column of the server's rows is dropped or reordered.
  it("lists the open reports of the namespace", async () => {
    seed("admin");
    render(<ReportsPanel />);
    const rows = within(await table())
      .getAllByRole("row")
      .slice(1);
    expect(listReports).toHaveBeenCalledTimes(1);
    expect(vi.mocked(listReports).mock.calls[0][0]).toEqual(SCOPE);
    expect(lastAsk()).toMatchObject({ states: OPEN, kinds: [], limit: 200, assignedToMe: false, filedByMe: false });
    expect(lastAsk()?.targetKey).toBeUndefined();
    expect(rows.map(item)).toEqual(["key-of-rep-1", "key-of-rep-2"]);
    const second = within(rows[1]).getAllByRole("cell");
    expect(second[0]).toHaveTextContent("Outdated");
    expect(second[1]).toHaveTextContent("Needs evidence");
    expect(second[3]).toHaveTextContent("ana@example.com");
    expect(second[4]).toHaveTextContent("lead@example.com");
    // Nobody took the first: a dash, not an empty cell.
    expect(within(rows[0]).getAllByRole("cell")[4]).toHaveTextContent("—");
    for (const name of ["Open", "Taken", "Needs evidence"]) expect(chip(name)).toHaveAttribute("aria-pressed", "true");
    for (const name of ["Resolved", "Dismissed", "Missing", "Incorrect", "Outdated"])
      expect(chip(name)).toHaveAttribute("aria-pressed", "false");
  });

  // Fails when a cut list shows no line, or the page guesses a cut from 200 rows that a
  // server one release behind answered without saying so.
  it("says the list is cut", async () => {
    seed("admin");
    vi.mocked(listReports).mockResolvedValue({ reports: LIST.reports, truncated: true });
    render(<ReportsPanel />);
    await table();
    expect(screen.getByText(CUT)).toBeVisible();
    cleanup();
    vi.mocked(listReports).mockResolvedValue({ reports: Array.from({ length: 200 }, (_, i) => row(`rep-${i}`)) });
    render(<ReportsPanel />);
    await screen.findByText("key-of-rep-0");
    expect(screen.queryByText(CUT)).toBeNull();
  });

  // Fails when a state renders as a blank list or as another state, when the 403 offers
  // Retry, or when an unread role reads.
  it.each<[string, Caller, () => void, () => Promise<void>]>([
    [
      "loading",
      "admin",
      () => vi.mocked(listReports).mockReturnValue(new Promise(() => {})),
      async () => {
        expect(await screen.findByRole("status", { name: "Loading reports" })).toBeInTheDocument();
        expect(screen.getByRole("group", { name: "Report filters" })).toBeVisible();
        expect(screen.queryByText("No open reports")).toBeNull();
      },
    ],
    [
      "none",
      "admin",
      () => vi.mocked(listReports).mockResolvedValue({ reports: [] }),
      async () => {
        expect(await screen.findByText("No open reports")).toBeVisible();
        expect(screen.getByText(/choose Report a problem/)).toBeVisible();
        expect(screen.getByRole("group", { name: "Report filters" })).toBeVisible();
        expect(screen.queryByRole("button", { name: "Clear filters" })).toBeNull();
      },
    ],
    [
      "none under filters",
      "admin",
      () => vi.mocked(listReports).mockResolvedValue({ reports: [] }),
      async () => {
        await screen.findByText("No open reports");
        await userEvent.click(chip("Resolved"));
        // Reports may exist, none match: not the empty state.
        await userEvent.click(await screen.findByRole("button", { name: "Clear filters" }));
        expect(await screen.findByText("No open reports")).toBeVisible();
        expect(lastAsk()).toMatchObject({ states: OPEN, kinds: [] });
      },
    ],
    [
      "a failed read",
      "admin",
      () => vi.mocked(listReports).mockRejectedValueOnce(refused(503, "BACKEND_UNAVAILABLE", "the store is away")),
      async () => {
        expect(await screen.findByText("Couldn't load reports")).toBeVisible();
        expect(screen.queryByText("No open reports")).toBeNull();
        expect(screen.getByRole("group", { name: "Report filters" })).toBeVisible();
        await userEvent.click(screen.getByRole("button", { name: "Retry" }));
        expect(await table()).toBeVisible();
        expect(listReports).toHaveBeenCalledTimes(2);
      },
    ],
    [
      "a refusal",
      "writer",
      () => vi.mocked(listReports).mockRejectedValue(refused(403, "AUTH_INSUFFICIENT", "the token names no person")),
      async () => {
        expect(await screen.findByText(/the token names no person/)).toBeVisible();
        expect(screen.queryByRole("button", { name: "Retry" })).toBeNull();
        expect(screen.queryByRole("group", { name: "Report filters" })).toBeNull();
        expect(screen.queryByText("No open reports")).toBeNull();
      },
    ],
    [
      "an unread role",
      "unread",
      () => window.history.replaceState(null, "", `${TAB}&report=rep-1`),
      async () => {
        expect(await screen.findByText(ROLE_LOADING)).toBeVisible();
        expect(screen.queryByRole("group", { name: "Report filters" })).toBeNull();
        // Neither the list nor the report the address names.
        expect(listReports).not.toHaveBeenCalled();
        expect(getReport).not.toHaveBeenCalled();
      },
    ],
  ])("shows each empty and failed state with its words: %s", async (_state, caller, arrange, check) => {
    seed(caller);
    arrange();
    render(<ReportsPanel />);
    await check();
  });

  // Fails when the filter is a comparison of names in the page: the server folds the token
  // onto the person, and the rows drawn are the ones it answers.
  it("sends assigned_to_me and never compares names", async () => {
    seed("admin");
    render(<ReportsPanel />);
    await table();
    // Rows whose assignee is nobody the page could match to the caller.
    vi.mocked(listReports).mockResolvedValue({ reports: [row("rep-9", { assignee: "someone-else" })] });
    await userEvent.click(chip("Assigned to me"));
    expect(await screen.findByText("key-of-rep-9")).toBeVisible();
    expect(listReports).toHaveBeenCalledTimes(2);
    expect(lastAsk()).toMatchObject({ assignedToMe: true, states: OPEN });
    expect(lastAsk()).not.toHaveProperty("assignee");
    expect(lastAsk()).not.toHaveProperty("reporter");
    expect(chip("Assigned to me")).toHaveAttribute("aria-pressed", "true");
    expect(screen.queryByText("key-of-rep-1")).toBeNull();
  });

  // Fails when the filter is a comparison of names in the page, when it is not sent beside
  // the assignment filter, or when Clear filters leaves it on.
  it("sends filed_by_me and never compares names", async () => {
    seed("admin");
    render(<ReportsPanel />);
    await table();
    // Rows whose reporter is nobody the page could match to the caller.
    vi.mocked(listReports).mockResolvedValue({ reports: [row("rep-9", { reporter: "someone-else" })] });
    await userEvent.click(chip("Filed by me"));
    expect(await screen.findByText("key-of-rep-9")).toBeVisible();
    expect(listReports).toHaveBeenCalledTimes(2);
    expect(lastAsk()).toMatchObject({ filedByMe: true, assignedToMe: false, states: OPEN });
    expect(lastAsk()).not.toHaveProperty("assignee");
    expect(lastAsk()).not.toHaveProperty("reporter");
    expect(chip("Filed by me")).toHaveAttribute("aria-pressed", "true");
    expect(screen.queryByText("key-of-rep-1")).toBeNull();
    // Both person filters may be on.
    await userEvent.click(chip("Assigned to me"));
    await waitFor(() => expect(lastAsk()).toMatchObject({ filedByMe: true, assignedToMe: true }));
    // No report under the filter is "none match", and clearing turns the filter off.
    vi.mocked(listReports).mockResolvedValue({ reports: [] });
    await userEvent.click(chip("Assigned to me"));
    await userEvent.click(await screen.findByRole("button", { name: "Clear filters" }));
    await waitFor(() => expect(lastAsk()).toMatchObject({ filedByMe: false, assignedToMe: false }));
    expect(chip("Filed by me")).toHaveAttribute("aria-pressed", "false");
  });

  // Fails when `filed=me` in the address, as a sent removal request's toast links, leaves
  // Filed by me off for an administrator, stays in the address, or changes what a
  // reporter-only caller lists.
  it("turns Filed by me on from the address once, for an administrator", async () => {
    window.history.replaceState(null, "", `${TAB}&filed=me`);
    seed("admin");
    render(<ReportsPanel />);
    await table();
    expect(vi.mocked(listReports).mock.calls[0][1]).toMatchObject({ filedByMe: true });
    expect(chip("Filed by me")).toHaveAttribute("aria-pressed", "true");
    await waitFor(() => expect(query("filed")).toBeNull());
    cleanup();
    vi.mocked(listReports).mockClear();
    window.history.replaceState(null, "", `${TAB}&filed=me`);
    seed("writer");
    render(<ReportsPanel />);
    await table();
    expect(vi.mocked(listReports).mock.calls[0][1]).toMatchObject({ filedByMe: false });
  });

  // Fails when a removal request's row says nothing of what it asks, or its requester does
  // not read what was done, or reads a hold.
  it("shows the requester what was done about their removal request", async () => {
    seed("writer");
    vi.mocked(listReports).mockResolvedValue({
      reports: [
        row("rep-r", {
          kind: "remove",
          state: "taken",
          target_kind: "document",
          target_key: "zoom://acme/weekly",
          updated_at: "2026-12-03T10:00:00Z",
          remove_what: "my_words",
          resolution_action: { kind: "speaker_erasure", ref: "3f1c" },
        }),
      ],
    });
    render(<ReportsPanel />);
    const [tr] = within(await table())
      .getAllByRole("row")
      .slice(1);
    expect(item(tr)).toBe("remove my words · zoom://acme/weekly");
    expect(within(tr).getByText("Your words are being removed (started Dec 3, 2026).")).toBeVisible();
    expect(tr.textContent).not.toMatch(/hold/i);
    expect(screen.getByRole("button", { name: "Removal request" })).toBeInTheDocument();
  });

  // Fails when a server that ignored the filter leaves the chip on, shows no notice, or has
  // its unfiltered rows drawn under the chip.
  it.each<[string, "assignedToMe" | "filedByMe", string]>([
    ["Assigned to me", "assignedToMe", "assigned_to_me"],
    ["Filed by me", "filedByMe", "filed_by_me"],
  ])("says a filter waits for the upgrade: %s", async (name, key, wire) => {
    seed("admin");
    render(<ReportsPanel />);
    await table();
    vi.mocked(listReports).mockImplementation(async (_id, opts) =>
      opts[key] ? { reports: [row("unfiltered")], ignored_args: [wire] } : { reports: [row("rep-3")] },
    );
    await userEvent.click(chip(name));
    expect(await screen.findByText(UPGRADE)).toBeVisible();
    expect(screen.getByText(UPGRADE)).toHaveAttribute("role", "status");
    expect(await screen.findByText("key-of-rep-3")).toBeVisible();
    expect(screen.queryByText("key-of-unfiltered")).toBeNull();
    expect(chip(name)).toHaveAttribute("aria-pressed", "false");
    expect(lastAsk()).toMatchObject({ [key]: false });
    // The chip going off by itself keeps the notice; the person's next filter clears it.
    await userEvent.click(chip("Missing"));
    await waitFor(() => expect(screen.queryByText(UPGRADE)).toBeNull());
  });

  // Fails when a refusal that a person filter caused replaces the panel, leaves either
  // person filter on, or hides the server's words: the queue read without them is still
  // the caller's.
  it.each<[string, string[]]>([
    ["Assigned to me", []],
    ["Filed by me", []],
    ["Filed by me", ["Assigned to me"]],
  ])("turns the filter off when the server refuses it: %s", async (pressed, on) => {
    seed("admin");
    render(<ReportsPanel />);
    await table();
    let refusing = false;
    vi.mocked(listReports).mockImplementation(async (_id, opts) => {
      const person = opts.assignedToMe || opts.filedByMe;
      if (person && refusing) throw refused(403, "AUTH_INSUFFICIENT", TIED);
      return { reports: [row(person ? "rep-4" : "rep-3")] };
    });
    for (const name of on) {
      await userEvent.click(chip(name));
      expect(await screen.findByText("key-of-rep-4")).toBeVisible();
    }
    refusing = true;
    await userEvent.click(chip(pressed));
    expect(await screen.findByText(new RegExp(TIED))).toHaveAttribute("role", "status");
    expect(await screen.findByText("key-of-rep-3")).toBeVisible();
    expect(screen.getByRole("group", { name: "Report filters" })).toBeVisible();
    // The refusal is of the person, which both filters need: both go off.
    for (const name of ["Assigned to me", "Filed by me"]) expect(chip(name)).toHaveAttribute("aria-pressed", "false");
    expect(lastAsk()).toMatchObject({ assignedToMe: false, filedByMe: false });
    // As the upgrade notice: the person's next filter clears the line.
    await userEvent.click(chip("Missing"));
    await waitFor(() => expect(screen.queryByText(new RegExp(TIED))).toBeNull());
  });

  // Fails when a writer sees the role line in place of the list, misses the heading or is
  // offered "Assigned to me" or "Filed by me"; when an administrator sees the heading or
  // misses either filter; or when a caller whose role the server decides is told the reports
  // are theirs.
  it.each<[Caller, boolean, boolean]>([
    ["admin", false, true],
    ["writer", true, false],
    ["decided by the server", false, false],
  ])("shows a reporter the reports they filed: %s", async (caller, heading, assigned) => {
    seed(caller);
    render(<ReportsPanel />);
    // The rows are what the server answered, for every caller.
    expect(within(await table()).getAllByRole("row")).toHaveLength(3);
    expect(listReports).toHaveBeenCalledTimes(1);
    expect(screen.queryAllByRole("heading", { name: "Reports you filed" })).toHaveLength(heading ? 1 : 0);
    expect(screen.queryAllByRole("button", { name: "Assigned to me" })).toHaveLength(assigned ? 1 : 0);
    expect(screen.queryAllByRole("button", { name: "Filed by me" })).toHaveLength(assigned ? 1 : 0);
  });

  // Fails when the item in the address is not sent to the server, or removing the chip
  // leaves it in the address or drops the focus to the page.
  it("filters to the item named in the address", async () => {
    window.history.replaceState(null, "", `${TAB}&key=refund-window`);
    seed("admin");
    // In <main> under the page's heading, as App draws the tab.
    render(
      <main id="main">
        <h1>Review queue</h1>
        <ReportsPanel />
      </main>,
    );
    await table();
    expect(lastAsk()).toMatchObject({ targetKey: "refund-window", states: OPEN });
    expect(screen.getByText("refund-window")).toBeVisible();
    await userEvent.click(screen.getByRole("button", { name: "Remove the item filter" }));
    await waitFor(() => expect(listReports).toHaveBeenCalledTimes(2));
    expect(lastAsk()?.targetKey).toBeUndefined();
    expect(query("key")).toBeNull();
    expect(query("tab")).toBe("reports");
    expect(screen.queryByRole("button", { name: "Remove the item filter" })).toBeNull();
    // The button pressed left with its chip: the focus is on the page's heading, not lost.
    expect(screen.getByRole("heading", { name: "Review queue" })).toHaveFocus();
  });

  // Fails when either row's Item cell is empty or shows the other's words.
  it("names a row with no target and a row whose document is withheld", async () => {
    seed("admin");
    vi.mocked(listReports).mockResolvedValue({
      reports: [
        row("rep-none", { kind: "missing", target_kind: "", target_key: "" }),
        row("rep-hidden", { target_kind: "document", target_key: "", target_version_text: "0" }),
        row("rep-doc", { target_kind: "document", target_key: "handbook/refunds.md" }),
      ],
    });
    render(<ReportsPanel />);
    const items = within(await table())
      .getAllByRole("row")
      .slice(1)
      .map(item);
    expect(items).toEqual(["Read report", "A document that is not shown to you", "handbook/refunds.md"]);
    expect(getReport).not.toHaveBeenCalled();
    const read = screen.getByRole("button", { name: "Read report" });
    expect(read).toHaveAttribute("data-focus-key", "report:rep-none");
    vi.mocked(getReport).mockResolvedValue({
      found: true,
      report: {
        ...detail("rep-none"),
        kind: "missing",
        target_kind: "",
        target_key: "",
        problem: "How do I file a refund?",
      },
    });
    await userEvent.click(read);
    const dialog = within(await screen.findByRole("dialog", { name: "Problem report" }));
    const question = await dialog.findByText("How do I file a refund?");
    expect(dialog.getByText("No memory or document linked")).toBeVisible();
    expect(question).toAppearBefore(dialog.getByRole("button", { name: "Take" }));
  });

  // Fails on any violation, such as a chip group with no name or a row button with no
  // accessible name.
  it("has no accessibility violation", async () => {
    seed("admin");
    const { container } = render(<ReportsPanel />);
    await table();
    expect(await axeViolations(container)).toEqual([]);
    await userEvent.click(screen.getByRole("button", { name: "key-of-rep-1" }));
    const dialog = await screen.findByRole("dialog", { name: "Problem report" });
    await within(dialog).findByText("The window is 14 days.");
    // The audit is of the report with its corrections read.
    await within(dialog).findByText("No correction was opened on this report.");
    expect(await axeViolations(dialog)).toEqual([]);
  });

  // Fails when the older read's rows replace the newer read's.
  it("ignores an answer that lands after the filter moved", async () => {
    seed("admin");
    const answers: Array<(list: ReportList) => void> = [];
    vi.mocked(listReports).mockImplementation(() => new Promise<ReportList>((resolve) => answers.push(resolve)));
    render(<ReportsPanel />);
    await waitFor(() => expect(answers).toHaveLength(1));
    await userEvent.click(chip("Resolved"));
    await waitFor(() => expect(answers).toHaveLength(2));
    // The newer read answers first, then the one it overtook.
    await act(async () => answers[1]({ reports: [row("newer")] }));
    expect(await screen.findByText("key-of-newer")).toBeVisible();
    await act(async () => answers[0]({ reports: [row("older")] }));
    expect(screen.getByText("key-of-newer")).toBeVisible();
    expect(screen.queryByText("key-of-older")).toBeNull();
    expect(await table()).not.toHaveAttribute("aria-busy");
  });

  // Fails when opening a report reads the list again or the report twice, or when more
  // than 50 rows are drawn before Show more.
  it("renders two hundred rows and one report without a second list read", async () => {
    seed("admin");
    vi.mocked(listReports).mockResolvedValue({
      reports: Array.from({ length: 200 }, (_, i) => row(`rep-${i}`)),
      truncated: true,
    });
    const { container } = render(<ReportsPanel />);
    // The rows are counted and found by their open buttons: a query by role walks every
    // element of the table for each match.
    const opens = () => container.querySelectorAll<HTMLElement>("[data-row-open]");
    await screen.findByText("key-of-rep-0");
    expect(opens()).toHaveLength(50);
    await userEvent.click(screen.getByText("key-of-rep-7"));
    const dialog = await screen.findByRole("dialog", { name: "Problem report" });
    expect(await within(dialog).findByText("The window is 14 days.")).toBeVisible();
    expect(query("report")).toBe("rep-7");
    await userEvent.click(within(dialog).getByRole("button", { name: "Close" }));
    await waitFor(() => expect(document.querySelector("[role='dialog']")).toBeNull());
    expect(query("report")).toBeNull();
    expect(listReports).toHaveBeenCalledTimes(1);
    expect(getReport).toHaveBeenCalledTimes(1);
    await userEvent.click(screen.getByText("Show 50 more"));
    await waitFor(() => expect(opens()).toHaveLength(100));
    expect(listReports).toHaveBeenCalledTimes(1);
  });

  // Fails when Answers is offered below admin, or its name leaves out the reports waiting.
  it("offers Answers to an admin alone, named with the answer reports waiting", async () => {
    answerReportsWait(2);
    seed("admin");
    render(<ReportsPanel />);
    await table();
    expect(within(await views()).getByRole("button", { name: "Answers (2 waiting)" })).toBeVisible();
    cleanup();
    seed("writer");
    render(<ReportsPanel />);
    await table();
    expect(within(await views()).queryByRole("button", { name: /^Answers/ })).toBeNull();
  });

  // Fails when the address or `startView` does not open Answers, the address's answer is
  // not its filter, or the report list is read while Answers shows.
  it("opens Answers from the address on its answer, and from startView, reading no reports", async () => {
    answerReportsWait(2);
    window.history.replaceState(null, "", ANSWERS_AT_X);
    seed("admin");
    render(<ReportsPanel />);
    await pressed("Answers (2 waiting)");
    await waitFor(() => expect(lastAnswersAsk()).toMatchObject({ run_id: "x" }));
    expect(screen.getByRole("button", { name: "Remove the answer filter" })).toBeVisible();
    cleanup();
    window.history.replaceState(null, "", TAB);
    render(<ReportsPanel startView="answers" />);
    await pressed("Answers (2 waiting)");
    await waitFor(() => expect(lastAnswersAsk()).toMatchObject({ open_only: true }));
    expect(listReports).not.toHaveBeenCalled();
    // List drops the view from the address and reads the reports; Answers writes it.
    await userEvent.click(within(await views()).getByRole("button", { name: "List" }));
    expect(await table()).toBeVisible();
    expect(query("reports_view")).toBeNull();
    await userEvent.click(within(await views()).getByRole("button", { name: "Answers (2 waiting)" }));
    expect(query("reports_view")).toBe("answers");
    expect(listReports).toHaveBeenCalledTimes(1);
  });

  // Fails when a worklist link followed while the list shows, as from the docked Ask AI,
  // leaves the panel on the list: the Review queue keeps the panel mounted.
  it("shows Answers on a link's answer without remounting", async () => {
    seed("admin");
    render(<ReportsPanel />);
    await table();
    const group = await views();
    act(() => {
      window.history.pushState(null, "", ANSWERS_AT_X);
      useStore.setState((st) => ({ navSeq: st.navSeq + 1 }));
    });
    await pressed("Answers");
    await waitFor(() => expect(lastAnswersAsk()).toMatchObject({ run_id: "x" }));
    expect(await views()).toBe(group);
  });

  // Fails when the boot's rewrite of the address, on a reload or a copied link, drops the
  // Answers view or its answer.
  it("keeps Answers and its answer through the boot's rewrite of the address", async () => {
    seed("admin");
    window.history.replaceState(null, "", ANSWERS_AT_X);
    act(() => useStore.getState().bootView("admin:review_queue"));
    expect([query("tab"), query("reports_view"), query("answer_run")]).toEqual(["reports", "answers", "x"]);
    render(<ReportsPanel />);
    await pressed("Answers");
    await waitFor(() => expect(lastAnswersAsk()).toMatchObject({ run_id: "x" }));
  });

  // Fails when a run left in the address by Runs filters the answers `startView` opens.
  it("opens startView's Answers on Waiting with no run a Runs address left", async () => {
    answerReportsWait(2);
    window.history.replaceState(null, "", `${QUEUE}?run=r1`);
    seed("admin");
    render(<ReportsPanel startView="answers" />);
    await pressed("Answers (2 waiting)");
    await waitFor(() => expect(lastAnswersAsk()).toMatchObject({ open_only: true }));
    expect(lastAnswersAsk()).not.toHaveProperty("run_id");
    expect(screen.queryByRole("button", { name: "Remove the answer filter" })).toBeNull();
  });

  // Fails when Answers outlives a `startView` that no longer asks for it, or leaves when
  // the address names it.
  it("goes back to the list once startView no longer asks for Answers", async () => {
    seed("admin");
    const view = render(<ReportsPanel startView="answers" />);
    await pressed("Answers");
    view.rerender(<ReportsPanel />);
    await pressed("List");
    expect(await table()).toBeVisible();
    cleanup();
    window.history.replaceState(null, "", `${TAB}&reports_view=answers`);
    const named = render(<ReportsPanel startView="answers" />);
    await pressed("Answers");
    named.rerender(<ReportsPanel />);
    await pressed("Answers");
  });
});
