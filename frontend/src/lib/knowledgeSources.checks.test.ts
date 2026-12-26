/**
 * A probe's checklist as the dashboard reads it: from a probe, from a refused check or add,
 * and from nothing else; and the GitHub add's repositories, ignore lists and key.
 */
import { describe, expect, it } from "vitest";
import { ApiError } from "./errors";
import {
  checkLines,
  emptySourceForm,
  githubItems,
  githubRepositories,
  pemKey,
  privateRepositories,
  pullsOffLine,
  pullsStatusLine,
  repositoryLine,
  sourceAddBody,
  sourceFormProblems,
  sourceFormTouched,
  sourceItemText,
  unattestedRepositories,
} from "./knowledgeSources";

const LINE = { name: "credential", outcome: "passed", detail: "The App key signs and installation 7 answers" };

describe("checkLines", () => {
  it("reads a probe's lines, keeping a step this build does not know", () => {
    const probe = { documents: 0, more: false, sample: [], checks: [LINE, { name: "later", outcome: "attention" }] };
    expect(checkLines(probe)).toEqual([LINE, { name: "later", outcome: "attention", detail: "" }]);
  });

  it("reads a refusal's lines", () => {
    const refused = new ApiError({
      status: 400,
      code: "CREDENTIAL_REFUSED",
      message: "refused",
      detail: { reason: "permission_refused", checks: [LINE, { name: "permissions", outcome: "refused" }] },
    });
    expect(checkLines(refused)?.map((l) => l.outcome)).toEqual(["passed", "refused"]);
  });

  it("reads nothing from an unrelated error or a probe without lines", () => {
    expect(checkLines(new ApiError({ status: 500, code: "INTERNAL", message: "boom" }))).toBeNull();
    expect(checkLines(new Error("boom"))).toBeNull();
    expect(checkLines({ documents: 0, more: false, sample: [] })).toBeNull();
    expect(checkLines({ checks: [{ name: "x", outcome: "unknown" }] })).toBeNull();
    expect(checkLines({ checks: [{ name: "x", outcome: "toString" }] })).toBeNull();
    expect(checkLines(null)).toBeNull();
  });
});

describe("a GitHub add's body", () => {
  it("takes repositories by name or link, once each whatever their case", () => {
    expect(githubRepositories("acme/api\nhttps://github.com/Acme/API\ngithub.com/acme/web.git, acme/docs/")).toEqual([
      "acme/api",
      "acme/web",
      "acme/docs/",
    ]);
  });

  it("names what keeps the form from being checked", () => {
    const form = { ...emptySourceForm(), kind: "github" as const, name: "issues", repositories: "acme/docs/" };
    expect(sourceFormProblems(form)).toEqual([
      "Not a repository (owner/name): acme/docs/.",
      "App ID: the GitHub App's id or client id.",
      "Installation ID: the number in the installation's settings address.",
      "Paste the App's private key.",
    ]);
  });

  it("counts a form holding only an ignore list as touched", () => {
    const form = { ...emptySourceForm(), kind: "github" as const };
    expect(sourceFormTouched(form)).toBe(false);
    for (const list of ["ignoreLabels", "ignoreIssueAuthors", "ignoreCommentAuthors"] as const) {
      expect(sourceFormTouched({ ...form, [list]: "wontfix" })).toBe(true);
    }
  });

  it("sends each repository with the ignore lists, and the key with its line breaks", () => {
    const form = {
      ...emptySourceForm(),
      kind: "github" as const,
      name: "issues",
      repositories: "acme/api",
      ignoreLabels: "wontfix, duplicate",
      ignoreIssueAuthors: "acme-bot",
      githubAppId: "12345",
      githubInstallationId: "42",
      credential: "-----BEGIN RSA PRIVATE KEY----- AAAA BBBB...CCCC -----END RSA PRIVATE KEY-----",
    };
    expect(githubItems(form)).toEqual([
      {
        type: "repository",
        owner: "acme",
        name: "api",
        ignore_labels: ["wontfix", "duplicate"],
        ignore_issue_authors: ["acme-bot"],
      },
    ]);
    const body = sourceAddBody("acme", "research", form, true);
    expect(body).not.toHaveProperty("config");
    expect(JSON.parse(String((body as { credential: string }).credential)).private_key).toBe(
      "-----BEGIN RSA PRIVATE KEY-----\nAAAABBBB...CCCC\n-----END RSA PRIVATE KEY-----\n",
    );
    expect(pemKey("not a key ")).toBe("not a key");
  });

  it("sends pulls on each repository only while the form reads pull requests", () => {
    const form = { ...emptySourceForm(), kind: "github" as const, repositories: "acme/api acme/web" };
    expect(githubItems(form)).toEqual([
      { type: "repository", owner: "acme", name: "api" },
      { type: "repository", owner: "acme", name: "web" },
    ]);
    expect(githubItems({ ...form, pulls: true, ignoreLabels: "wontfix" })).toEqual([
      { type: "repository", owner: "acme", name: "api", pulls: true, ignore_labels: ["wontfix"] },
      { type: "repository", owner: "acme", name: "web", pulls: true, ignore_labels: ["wontfix"] },
    ]);
    expect(sourceItemText({ type: "repository", id: "acme/api", pulls: true })).toBe(
      "repository acme/api (with pull requests)",
    );
  });

  it("words what turning pull requests off removes, and how their reading stands", () => {
    expect(pullsOffLine("acme/api", 1)).toBe(
      "Turning pull requests off removes 1 stored pull request of acme/api and their links. Turning them back on reads them again.",
    );
    expect(pullsOffLine("acme/api", 1200)).toContain("removes 1,200 stored pull requests of acme/api");
    const state = {
      repository: "acme/api",
      status: "ok",
      reason: "",
      reset_at: "",
      documents: 4,
      backfill_stamp: "2026-03-01T10:00:00Z",
    };
    expect(pullsStatusLine({ ...state, pulls_status: "backfilling" })).toBe(
      "Reading the earlier pull requests over the next passes (listed up to 2026-03-01 so far).",
    );
    expect(pullsStatusLine({ ...state, pulls_status: "deferred", backfill_stamp: "" })).toBe(
      "Reading the earlier pull requests waits for GitHub's rate limit.",
    );
    expect(pullsStatusLine({ ...state, pulls_status: "missing_permission" })).toContain("Pull requests: read");
    expect(pullsStatusLine({ ...state, pulls_status: "ok" })).toBe("");
    expect(pullsStatusLine(undefined)).toBe("");
    // The repository's line in the source's details counts the pull requests among its copies.
    expect(repositoryLine({ ...state, pull_documents: 3 })).toBe("Read; 4 copies, 3 of them pull requests");
    expect(repositoryLine({ ...state, documents: 1, pull_documents: 1 })).toBe(
      "Read; 1 copy, 1 of them a pull request",
    );
    expect(repositoryLine(state)).toBe("Read; 4 copies");
  });

  it("names the private repositories a probe found and a refused update", () => {
    const probe = {
      documents: 0,
      more: false,
      sample: [],
      repositories: [
        { repository: "acme/api", id: 1, private: false, installed: true },
        { repository: "acme/secret", id: 2, private: true, installed: true },
      ],
    };
    expect(privateRepositories(probe)).toEqual(["acme/secret"]);
    const refused = new ApiError({
      status: 422,
      code: "BAD_CONFIG",
      message: "private",
      detail: { reason: "private_not_attested", repositories: ["acme/secret"] },
    });
    expect(unattestedRepositories(refused)).toEqual(["acme/secret"]);
    expect(unattestedRepositories(new ApiError({ status: 422, code: "BAD_CONFIG", message: "x" }))).toBeNull();
  });
});
