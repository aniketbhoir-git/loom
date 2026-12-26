// The assistant's conversations in this browser: who sees them, how long and how much is
// kept, and that no late write brings back what a sign-out, another person, Delete or
// Delete all removed.
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { EPOCH_KEY, INDEX_KEY, SETS_KEY, forgetAssistantConversations } from "../../lib/assistantStorage";
import { forgetOtherPeople, readIndex } from "./storedIndex";
import { setPageOwner } from "../../api";
import {
  ANSWER_MAX_MS,
  ConversationDeleted,
  KEPT_TURNS,
  StorageRefused,
  adoptEpoch,
  deleteAllConversations,
  deleteConversation,
  forgetChosen,
  listConversations,
  mergeTurns,
  randomId,
  readChosen,
  readConversation,
  saveChosen,
  saveConversation,
  type Conversation,
  type Turn,
} from "./conversations";

function jwt(payload: Record<string, unknown>): string {
  const b64 = (s: string) => btoa(s).replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/, "");
  return `${b64(JSON.stringify({ alg: "HS256" }))}.${b64(JSON.stringify(payload))}.sig`;
}

const alice = { subject: "alice", org: "acme", scope: "-", user: "-" };
const turn = (i: number, state: Turn["state"] = "done"): Turn => ({
  id: `t${i}`,
  question: `q${i}`,
  answer: `a${i}`,
  state,
  at: i,
});
const conv = (id: string, turns: Turn[], extra: Partial<Conversation> = {}): Conversation => ({
  id,
  owner: alice,
  namespace: "team",
  title: "q0",
  turns,
  trimmed: false,
  updated: Date.now(),
  ...extra,
});
const all = () => true;

beforeEach(() => {
  localStorage.clear();
  localStorage.setItem("loom_token_v1", jwt({ sub: "alice", org: "acme" }));
  adoptEpoch(null);
});
afterEach(() => {
  vi.useRealTimers();
  vi.unstubAllGlobals();
  localStorage.clear();
});

describe("stored conversations", () => {
  it("drops the oldest cards' snapshots before any question or answer when it is over its size", () => {
    // Ten card turns of about 30 KB each: over the stored size with every snapshot kept.
    const big = "x".repeat(30 * 1024);
    const cards: Turn[] = Array.from({ length: 10 }, (_, i) => ({
      id: `c${i}`,
      question: `card ${i}`,
      answer: "",
      state: "card",
      card: { op: "memory.inspect", args: {}, data: big, readAt: i },
      at: i,
    }));
    saveConversation(conv("big", [turn(0), ...cards]));
    const back = readConversation("big", alice, { answering: "kept" });
    // Every turn is kept, the first question included; the oldest snapshots went, the newest stayed.
    expect(back?.turns.map((t) => t.id)).toEqual(["t0", ...cards.map((c) => c.id)]);
    expect(back?.trimmed).toBe(false);
    expect(back?.turns[1].card?.data).toBeUndefined();
    expect(back?.turns[1].card?.readAt).toBe(0);
    expect(back?.turns.at(-1)?.card?.data).toBe(big);
  });

  it("makes ids from getRandomValues, which works without randomUUID", () => {
    vi.stubGlobal("crypto", { getRandomValues: crypto.getRandomValues.bind(crypto), randomUUID: undefined });
    const a = randomId();
    expect(a).toMatch(/^[0-9a-f]{32}$/);
    expect(randomId()).not.toBe(a);
  });

  it("lists only the owner's, by subject, org, read scope and read user, and only readable namespaces", () => {
    saveConversation(conv("c1", [turn(0)]));
    saveConversation(conv("c2", [turn(0)], { owner: { ...alice, scope: "own_user", user: "u1" } }));
    saveConversation(conv("c3", [turn(0)], { namespace: "secret" }));
    expect(listConversations(alice, (ns) => ns !== "secret").map((e) => e.id)).toEqual(["c1"]);
    expect(listConversations({ ...alice, scope: "own_user", user: "u1" }, all).map((e) => e.id)).toEqual(["c2"]);
    expect(readConversation("c2", alice)).toBeNull();
  });

  it(`keeps the newest ${KEPT_TURNS} turns and says older ones were not kept`, () => {
    const turns = Array.from({ length: 30 }, (_, i) => turn(i));
    saveConversation(conv("c1", turns));
    const back = readConversation("c1", alice);
    expect(back?.turns).toHaveLength(KEPT_TURNS);
    expect(back?.turns[0].id).toBe("t5");
    expect(back?.trimmed).toBe(true);
  });

  it("leaves out a turn saved mid-stream, and reads it as stopped once no tab answers it", () => {
    saveConversation(conv("c1", [turn(0), { ...turn(1, "answering"), answer: "Ada", at: Date.now() }]));
    expect(readConversation("c1", alice)?.turns.map((t) => t.id)).toEqual(["t0"]);
    const back = readConversation("c1", alice, { answering: "stopped" });
    expect(back?.turns[1]).toMatchObject({ state: "stopped", answer: "Ada" });
  });

  it("reads a turn's stored scope back as an answer's, and drops one that is no record", () => {
    const scope = {
      searched: ["Wiki", 3],
      coverage: [{ leg: "knowledge", state: "skipped" }, { leg: 1 }],
      wrappedUp: true,
      notChecked: [{ op: "memory.search", label: "Searching memories" }, { op: "x" }],
    };
    saveConversation(
      conv("c1", [{ ...turn(0), scope } as unknown as Turn, { ...turn(1), scope: "x" } as unknown as Turn]),
    );
    const back = readConversation("c1", alice);
    expect(back?.turns[0].scope).toEqual({
      searched: ["Wiki"],
      coverage: [{ leg: "knowledge", state: "skipped", reason: "" }],
      wrappedUp: true,
      notChecked: [{ op: "memory.search", label: "Searching memories" }],
    });
    expect(back?.turns[1]).not.toHaveProperty("scope");
  });

  it("reads a turn's stored coverage back as an answer's, and drops one it cannot read", () => {
    const coverage = { complete: false, summary: "One source is behind.", extra: 1 };
    saveConversation(
      conv("c1", [
        { ...turn(0), coverage } as unknown as Turn,
        { ...turn(1), coverage: { complete: false, summary: 3 } } as unknown as Turn,
      ]),
    );
    const back = readConversation("c1", alice);
    expect(back?.turns[0].coverage).toEqual({ complete: false, summary: "One source is behind." });
    expect(back?.turns[1]).not.toHaveProperty("coverage");
  });

  it("keeps a turn's cost and time only when they read as a completion", () => {
    const estimated = { costUsd: 0.0123, costStatus: "estimated" as const, durationMs: 4100 };
    const unknown = { costUsd: null, costStatus: "unknown" as const, durationMs: 900 };
    const broken = [
      { costUsd: 0, costStatus: "unknown", durationMs: 900 },
      { costUsd: null, costStatus: "reported", durationMs: 900 },
      { costUsd: 0.5, costStatus: "guessed", durationMs: 900 },
      { costUsd: 0.5, costStatus: "reported" },
      "Cost $0.50",
    ];
    // A key no completion has is not kept.
    const extra = { ...estimated, note: "edited" };
    const turns = [estimated, unknown, extra, ...broken].map((completion, i) => ({
      ...turn(i),
      completion: completion as Turn["completion"],
    }));
    saveConversation(conv("c1", turns));
    const back = readConversation("c1", alice)?.turns ?? [];
    expect(back.map((t) => t.completion)).toEqual([estimated, unknown, estimated, ...broken.map(() => undefined)]);
    expect(back.every((t, i) => t.answer === `a${i}`)).toBe(true);
  });

  // A reload offers the thumbs only on a run whose completion kept its id and label flag.
  it("keeps a completion's run and whether it takes a label, each only when it reads as one", () => {
    const ran = { costUsd: 0.0123, costStatus: "estimated" as const, durationMs: 4100 };
    const labelled = { ...ran, runId: `assistant-${"0".repeat(32)}`, feedbackRecorded: true, feedbackNoteChars: 500 };
    const odd = { ...ran, runId: 7, feedbackRecorded: "yes", feedbackNoteChars: 500 };
    const turns = [labelled, odd].map((completion, i) => ({
      ...turn(i),
      completion: completion as Turn["completion"],
    }));
    saveConversation(conv("c1", turns));
    expect(readConversation("c1", alice)?.turns.map((t) => t.completion)).toEqual([labelled, ran]);
  });

  it("keeps of a turn's stored steps only those with a label, as an older build stored none", () => {
    const labelled = {
      op: "knowledge.search",
      ok: true,
      origin: "model_tool",
      durationMs: 3,
      phase: "searching",
      label: "Searching Wiki",
    };
    const older = { op: "memory.search", text: "Searched memories", ok: true };
    saveConversation(conv("c1", [{ ...turn(0), steps: [labelled, older] } as unknown as Turn, turn(1)]));
    const back = readConversation("c1", alice)?.turns ?? [];
    expect(back[0].steps).toEqual([labelled]);
    expect(back[1]).not.toHaveProperty("steps");
  });

  /** A chart whose spec holds `kb` KB. */
  const chartOf = (title: string, kb: number) => ({
    title,
    mark: "bar" as const,
    x: "month",
    y: "count",
    color: null,
    receipt: "sha256:ab12/40",
    points: 3,
    lowerBound: false,
    spec: { values: "x".repeat(kb * 1024) },
  });

  it("drops the oldest answers' charts before any turn when it is over its size, and counts them", () => {
    // Six answers, each with one chart of about 60 KB: over the stored size with every chart kept.
    const charted: Turn[] = Array.from({ length: 6 }, (_, i) => ({ ...turn(i), charts: [chartOf(`chart ${i}`, 60)] }));
    saveConversation(conv("big", charted));
    const back = readConversation("big", alice)?.turns ?? [];
    // Every turn is kept; the two oldest answers' charts went, counted, and the rest stayed.
    expect(back.map((t) => t.id)).toEqual(charted.map((t) => t.id));
    expect(back.map((t) => t.chartsNotKept)).toEqual([1, 1, undefined, undefined, undefined, undefined]);
    expect(back.map((t) => t.charts?.length)).toEqual([undefined, undefined, 1, 1, 1, 1]);
    expect(back.at(-1)?.charts?.[0]).toEqual(charted.at(-1)?.charts?.[0]);
  });

  it("measures each answer's charts once, serialising the conversation at most three times", () => {
    // Twenty answers of about 20 KB of charts each: eight answers' charts must go.
    const charted: Turn[] = Array.from({ length: 20 }, (_, i) => ({ ...turn(i), charts: [chartOf(`c${i}`, 20)] }));
    const serialised = vi.spyOn(JSON, "stringify");
    try {
      saveConversation(conv("long", charted));
      const whole = serialised.mock.calls.filter(([v]) => typeof v === "object" && v !== null && "turns" in v);
      expect(whole.length).toBeLessThanOrEqual(3);
    } finally {
      serialised.mockRestore();
    }
    const back = readConversation("long", alice)?.turns ?? [];
    expect(back).toHaveLength(20);
    const kept = back.findIndex((t) => t.charts);
    expect(kept).toBeGreaterThan(0);
    expect(back.slice(0, kept).every((t) => t.chartsNotKept === 1 && !t.charts)).toBe(true);
    expect(back.slice(kept).every((t) => t.charts?.length === 1 && !t.chartsNotKept)).toBe(true);
  });

  it("drops the charts of a conversation's one answer when they alone are over its size", () => {
    saveConversation(conv("one", [{ ...turn(0), charts: [chartOf("big", 300)] }]));
    const back = readConversation("one", alice)?.turns ?? [];
    expect(back.map((t) => t.id)).toEqual(["t0"]);
    expect(back[0].chartsNotKept).toBe(1);
    expect(back[0]).not.toHaveProperty("charts");
    expect(back[0].answer).toBe("a0");
  });

  it("reads a turn's stored charts only as lists of charts, and its count not kept only as one", () => {
    const kept = {
      title: "By month",
      mark: "line",
      x: "month",
      y: "count",
      color: "region",
      receipt: "sha256:ab12/40",
      points: 2,
      lowerBound: true,
      spec: { title: "By month" },
    };
    const dropped = { title: "By week", reason: "rows_cut" };
    saveConversation(
      conv("c1", [
        {
          ...turn(0),
          charts: [kept, { ...kept, mark: "image" }, null],
          chartsDropped: [dropped, { reason: 3 }],
          chartsNotKept: 2,
        } as unknown as Turn,
        { ...turn(1), charts: "x", chartsDropped: "x", chartsNotKept: "2" } as unknown as Turn,
        { ...turn(2), chartsNotKept: 1.5 } as unknown as Turn,
      ]),
    );
    const back = readConversation("c1", alice)?.turns ?? [];
    expect(back[0]).toMatchObject({ charts: [kept], chartsDropped: [dropped], chartsNotKept: 2 });
    for (const t of back.slice(1)) {
      expect(t).not.toHaveProperty("charts");
      expect(t).not.toHaveProperty("chartsDropped");
      expect(t).not.toHaveProperty("chartsNotKept");
    }
  });

  it("keeps a turn saved mid-stream as it is when asked to, for a save to write it back", () => {
    saveConversation(conv("c1", [turn(0), { ...turn(1, "answering"), at: Date.now() }]));
    expect(readConversation("c1", alice, { answering: "kept" })?.turns[1].state).toBe("answering");
  });

  it("reads a turn still answering after ANSWER_MAX_MS as stopped in every mode", () => {
    const old = Date.now() - ANSWER_MAX_MS - 1000;
    saveConversation(conv("c1", [turn(0), { ...turn(1, "answering"), at: old }]));
    expect(readConversation("c1", alice)?.turns[1].state).toBe("stopped");
    expect(readConversation("c1", alice, { answering: "kept" })?.turns[1].state).toBe("stopped");
  });

  it("reads a turn's label back only when it is one this build knows", () => {
    saveConversation(
      conv("c1", [
        { ...turn(0), feedback: "partly_correct" },
        { ...turn(1), feedback: "retracted" as never },
      ]),
    );
    const [kept, unknown] = readConversation("c1", alice)?.turns ?? [];
    expect(kept.feedback).toBe("partly_correct");
    expect(unknown).not.toHaveProperty("feedback");
    expect(unknown).toMatchObject({ id: "t1", answer: "a1" });
  });

  it("deletes what is 30 days old on the next read", () => {
    const old = Date.now() - 31 * 24 * 3600 * 1000;
    saveConversation(conv("c1", [turn(0)], { updated: old }));
    saveConversation(conv("c2", [turn(0)]));
    expect(listConversations(alice, all).map((e) => e.id)).toEqual(["c2"]);
    expect(localStorage.getItem("loom_assistant_c_c1")).toBeNull();
  });

  it("drops the oldest conversations past 2 MB in all", () => {
    const big = "x".repeat(200 * 1024);
    for (let i = 0; i < 12; i++)
      saveConversation(conv(`c${i}`, [{ ...turn(0), answer: big }], { updated: Date.now() - (12 - i) * 1000 }));
    const ids = listConversations(alice, all).map((e) => e.id);
    expect(ids).toContain("c11");
    expect(ids).not.toContain("c0");
    expect(readIndex().entries.reduce((n, e) => n + e.bytes, 0)).toBeLessThanOrEqual(2 * 1024 * 1024);
  });

  it("refuses a write for a deleted id, so a late write cannot bring it back", () => {
    saveConversation(conv("c1", [turn(0)]));
    deleteConversation("c1");
    expect(() => saveConversation(conv("c1", [turn(0), turn(1)]))).toThrow(ConversationDeleted);
    expect(localStorage.getItem("loom_assistant_c_c1")).toBeNull();
  });

  it("refuses every write after another tab's sign-out, even once that tab's epoch is read", () => {
    saveConversation(conv("c1", [turn(0, "answering")]));
    // Tab A signs out while this tab (B) still streams: the token goes and the epoch moves.
    forgetAssistantConversations();
    localStorage.removeItem("loom_token_v1");
    expect(saveConversation(conv("c1", [turn(0)]))).toBe(false);
    // Even under the new epoch there is no token of the page's person to write as.
    adoptEpoch(null);
    expect(saveConversation(conv("c1", [turn(0)]))).toBe(false);
    expect(localStorage.getItem("loom_assistant_c_c1")).toBeNull();
    expect(readIndex().entries).toEqual([]);
  });

  it("refuses a write once another person's token is the stored one", () => {
    setPageOwner({ authenticated: true, subject: "alice", org: "acme" });
    localStorage.setItem("loom_token_v1", jwt({ sub: "mallory", org: "acme" }));
    expect(saveConversation(conv("c1", [turn(0)]))).toBe(false);
    setPageOwner(null);
  });

  it("deletes what another person stored when someone else signs in here", () => {
    saveConversation(conv("c1", [turn(0)]));
    expect(forgetOtherPeople("alice", "acme")).toBe(false);
    expect(forgetOtherPeople("mallory", "acme")).toBe(true);
    expect(localStorage.getItem("loom_assistant_c_c1")).toBeNull();
    expect(readIndex().entries).toEqual([]);
  });

  it("Delete all bumps the epoch: another tab's write under the old one is refused", () => {
    saveConversation(conv("c1", [turn(0)]));
    const epoch = Number(localStorage.getItem(EPOCH_KEY) || "0");
    deleteAllConversations(alice);
    expect(Number(localStorage.getItem(EPOCH_KEY))).toBe(epoch + 1);
    expect(listConversations(alice, all)).toEqual([]);
    // Another tab bumps the epoch again: this tab's is now the old one.
    localStorage.setItem(EPOCH_KEY, String(epoch + 2));
    expect(saveConversation(conv("c3", [turn(0)]))).toBe(false);
  });

  it("drops a tombstone after 30 days, and on an epoch bump", () => {
    vi.useFakeTimers({ now: Date.now() });
    deleteConversation("c1");
    expect(readIndex().tombstones.c1).toBeDefined();
    vi.setSystemTime(Date.now() + 31 * 24 * 3600 * 1000);
    listConversations(alice, all);
    expect(readIndex().tombstones.c1).toBeUndefined();
    deleteConversation("c2");
    deleteAllConversations(alice);
    expect(readIndex().tombstones).toEqual({});
  });

  it("writes nothing when storage refuses even after making room, and says so", () => {
    saveConversation(conv("c1", [turn(0)]));
    const setItem = vi.spyOn(Storage.prototype, "setItem").mockImplementation(() => {
      throw new DOMException("full", "QuotaExceededError");
    });
    expect(() => saveConversation(conv("c2", [turn(0)]))).toThrow();
    setItem.mockRestore();
    expect(localStorage.getItem(INDEX_KEY)).toContain("c1");
  });

  it("leaves no key behind for a new conversation whose index entry was refused, and keeps an existing one's", () => {
    // The conversation's key fits; the index write after it is refused, every time.
    const real = Storage.prototype.setItem;
    const refuseIndex = () =>
      vi.spyOn(Storage.prototype, "setItem").mockImplementation(function (this: Storage, key: string, value: string) {
        if (key === INDEX_KEY) throw new DOMException("full", "QuotaExceededError");
        real.call(this, key, value);
      });
    let spy = refuseIndex();
    expect(() => saveConversation(conv("c1", [turn(0)]))).toThrow(StorageRefused);
    spy.mockRestore();
    expect(localStorage.getItem("loom_assistant_c_c1")).toBeNull();
    expect(readIndex().entries).toEqual([]);

    saveConversation(conv("c2", [turn(0)]));
    spy = refuseIndex();
    expect(() => saveConversation(conv("c2", [turn(0), turn(1)]))).toThrow(StorageRefused);
    spy.mockRestore();
    expect(localStorage.getItem("loom_assistant_c_c2")).not.toBeNull();
    expect(readIndex().entries.map((e) => e.id)).toEqual(["c2"]);
  });

  it("stops listing a conversation whose key went to make room when the save is refused anyway", () => {
    saveConversation(conv("old", [turn(0)], { updated: Date.now() - 2000 }));
    saveConversation(conv("kept", [turn(0)], { updated: Date.now() - 1000 }));
    // Every write of the new conversation is refused; the index shrinking fits.
    const real = Storage.prototype.setItem;
    const spy = vi.spyOn(Storage.prototype, "setItem").mockImplementation(function (
      this: Storage,
      key: string,
      value: string,
    ) {
      if (key === "loom_assistant_c_new") throw new DOMException("full", "QuotaExceededError");
      real.call(this, key, value);
    });
    expect(() => saveConversation(conv("new", [turn(0)]))).toThrow(StorageRefused);
    spy.mockRestore();
    const listed = readIndex().entries.map((e) => e.id);
    for (const id of listed) expect(localStorage.getItem(`loom_assistant_c_${id}`)).not.toBeNull();
    expect(listed).toEqual(["kept"]);
  });

  it("merges two tabs' copies turn by turn, the newer copy of each turn winning", () => {
    const mine = [turn(0), { ...turn(1), answer: "mine", at: 5 }];
    const theirs = [turn(0), { ...turn(1), answer: "theirs", at: 9 }, turn(2)];
    expect(mergeTurns(mine, theirs).map((t) => t.answer)).toEqual(["a0", "theirs", "a2"]);
  });
});

describe("the namespaces chosen for an answer", () => {
  it("reads back the names saved for the same owner and home", () => {
    saveChosen(alice, "docs", ["docs-public", "col-ab12"]);
    expect(readChosen(alice, "docs")).toEqual(["docs-public", "col-ab12"]);
    expect(readChosen(alice, "team")).toBeNull();
  });

  it("reads nothing for another owner: another subject, or the same one under another read user", () => {
    saveChosen(alice, "docs", ["docs-public"]);
    expect(readChosen({ ...alice, subject: "bob" }, "docs")).toBeNull();
    expect(readChosen({ ...alice, user: "u-2" }, "docs")).toBeNull();
  });

  it("forgets only that owner's choice on that home", () => {
    const bob = { ...alice, subject: "bob" };
    saveChosen(alice, "docs", ["a"]);
    saveChosen(alice, "team", ["b"]);
    saveChosen(bob, "docs", ["c"]);
    forgetChosen(alice, "docs");
    expect(readChosen(alice, "docs")).toBeNull();
    expect(readChosen(alice, "team")).toEqual(["b"]);
    expect(readChosen(bob, "docs")).toEqual(["c"]);
  });

  it("keeps the newest 50", () => {
    for (let i = 0; i < 51; i++) saveChosen(alice, `ns-${i}`, [`n-${i}`]);
    expect(readChosen(alice, "ns-0")).toBeNull();
    expect(readChosen(alice, "ns-1")).toEqual(["n-1"]);
    expect(readChosen(alice, "ns-50")).toEqual(["n-50"]);
    expect(JSON.parse(localStorage.getItem(SETS_KEY) ?? "[]")).toHaveLength(50);
  });

  it("writes nothing once this tab may not: another tab bumped the epoch, or the token is another person's", () => {
    saveChosen(alice, "docs", ["a"]);
    localStorage.setItem(EPOCH_KEY, String(Number(localStorage.getItem(EPOCH_KEY) || "0") + 1));
    saveChosen(alice, "team", ["b"]);
    forgetChosen(alice, "docs");
    expect(readChosen(alice, "team")).toBeNull();
    expect(readChosen(alice, "docs")).toEqual(["a"]);

    adoptEpoch(null);
    setPageOwner({ authenticated: true, subject: "alice", org: "acme" });
    localStorage.setItem("loom_token_v1", jwt({ sub: "mallory", org: "acme" }));
    saveChosen(alice, "team", ["b"]);
    expect(readChosen(alice, "team")).toBeNull();
    setPageOwner(null);
  });

  it("goes when another person signs in, theirs kept", () => {
    const bob = { ...alice, subject: "bob" };
    saveChosen(alice, "docs", ["a"]);
    saveChosen(bob, "docs", ["b"]);
    saveChosen({ ...alice, org: "other" }, "docs", ["c"]);
    expect(forgetOtherPeople("alice", "acme")).toBe(true);
    expect(readChosen(alice, "docs")).toEqual(["a"]);
    expect(readChosen(bob, "docs")).toBeNull();
    expect(readChosen({ ...alice, org: "other" }, "docs")).toBeNull();
    expect(forgetOtherPeople("alice", "acme")).toBe(false);
  });

  it("goes with the conversations at a sign-out", () => {
    saveChosen(alice, "docs", ["docs-public"]);
    forgetAssistantConversations();
    expect(localStorage.getItem(SETS_KEY)).toBeNull();
    expect(readChosen(alice, "docs")).toBeNull();
  });

  it("reads an unreadable store as nothing remembered", () => {
    localStorage.setItem(SETS_KEY, "{not json");
    expect(readChosen(alice, "docs")).toBeNull();
    localStorage.setItem(SETS_KEY, JSON.stringify([{ owner: alice, home: "docs", names: [1] }]));
    expect(readChosen(alice, "docs")).toBeNull();
  });
});
