import { afterEach, describe, expect, it, vi } from "vitest";
import { answerLabelWords, closeAnswerFeedback, listAnswerFeedback } from "./answerFeedback";

afterEach(() => {
  vi.unstubAllGlobals();
});

describe("listAnswerFeedback", () => {
  // Fails when the list goes to another op or path, or when the body loses or renames a
  // field: the server serves an unknown field and names it in `ignored_args`, so a misspelt
  // filter would list every answer.
  it("posts the namespace, the filters and the cursor to the op", async () => {
    const page = { items: [], next_cursor: "" };
    const fetchMock = vi.fn(async (_url: string, _init?: RequestInit) => Response.json(page));
    vi.stubGlobal("fetch", fetchMock);
    const sent: Parameters<typeof listAnswerFeedback>[0] = {
      org: "acme",
      namespace: "support",
      labels: ["wrong", "unsure"],
      labeler_kind: "person",
      include_notes: true,
      open_only: true,
      limit: 20,
      cursor: "c-1",
    };
    const got = await listAnswerFeedback(sent);
    expect(got).toEqual(page);
    const [[url, init]] = fetchMock.mock.calls;
    expect(url.split("/v1/")[1]).toBe("assistant.feedback.list");
    expect(init?.method).toBe("POST");
    const { consumer: _every, ...body } = JSON.parse(String(init?.body));
    expect(body).toEqual(sent);
  });
});

describe("closeAnswerFeedback", () => {
  // Fails when the close goes to another op, or drops the run or the labeler it settles.
  it("posts the run and the labeler to the op", async () => {
    const fetchMock = vi.fn(async (_url: string, _init?: RequestInit) => Response.json({ closed: true }));
    vi.stubGlobal("fetch", fetchMock);
    const sent = { org: "acme", run_id: `assistant-${"a".repeat(32)}`, labeler: "ada@example.com" };
    expect(await closeAnswerFeedback(sent)).toEqual({ closed: true });
    const [[url, init]] = fetchMock.mock.calls;
    expect(url.split("/v1/")[1]).toBe("assistant.feedback.close");
    const { consumer: _every, ...body } = JSON.parse(String(init?.body));
    expect(body).toEqual(sent);
  });
});

describe("answerLabelWords", () => {
  // Fails when a list or a card shows a wire word, or drops a label this build does not know.
  it("words each label and keeps an unknown one as sent", () => {
    expect(["wrong", "partly_correct", "unsure", "correct", "retracted"].map(answerLabelWords)).toEqual([
      "Wrong",
      "Partly correct",
      "Unsure",
      "Correct",
      "Retracted",
    ]);
    expect(answerLabelWords("doubtful")).toBe("doubtful");
  });
});
