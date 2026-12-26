import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import userEvent from "@testing-library/user-event";
import { cleanup, render, screen, waitFor, within } from "../test/rtl";
import * as api from "../api/structure";
import * as sources from "../api/knowledgeSources";
import type { KnowledgeSourceList } from "../lib/knowledgeSources";
import type { OntologyEntry } from "../api/structure";
import { ApiError } from "../lib/errors";
import { useStore } from "../lib/state";
import { toast } from "../components/Toast";
import { DerivedRuleDialog, pastLimit, refusalOf } from "./DerivedRuleDialog";

vi.mock("../api/structure", async (original) => ({
  ...(await original<typeof import("../api/structure")>()),
  registerDerivedRule: vi.fn(async () => ({ registered: true })),
}));
vi.mock("../api/knowledgeSources", async (original) => ({
  ...(await original<typeof import("../api/knowledgeSources")>()),
  listKnowledgeSources: vi.fn(),
}));
vi.mock("../components/Toast", () => ({ toast: vi.fn(), toastError: vi.fn() }));

const scope = { org: "acme", namespace: "team" };
const STORED: OntologyEntry = {
  kind: "relation_verb",
  name: "fix_scope",
  status: "accepted",
  description: "Issues a change reaches.",
  cardinality: "",
  created_by: "ana@example.com",
  updated_at: "2026-11-02T10:00:00Z",
  aliases: [],
  usage_notes: "",
  code_refs: [],
  code_refs_declared: [],
  code_refs_hidden: 0,
  code_refs_unread: false,
  transitive: false,
  rejected: false,
  reserved: false,
  shadowed: false,
  derived: {
    path: [
      { relation: "fixes", direction: "out", optional: false },
      { relation: "parent_of", direction: "in", optional: true },
    ],
    project: "component",
  },
};

/** Picks an item of a Click UI Select: its options open in a popover dialog, the last one open. */
async function pick(label: string, option: string) {
  await userEvent.click(screen.getByLabelText(label));
  const options = (await screen.findAllByRole("dialog")).at(-1) as HTMLElement;
  await userEvent.click(await within(options).findByText(option));
}

function open(rule: OntologyEntry | null, maxPath: number | null = 3) {
  const closed = vi.fn();
  const saved = vi.fn();
  render(
    <DerivedRuleDialog
      rule={rule}
      relations={["fixes", "parent_of"]}
      maxPath={maxPath}
      onClose={closed}
      onSaved={saved}
    />,
  );
  return { closed, saved };
}

beforeEach(() => {
  useStore.setState({ identity: { ...scope, agent: "loom-ui" } });
  vi.mocked(sources.listKnowledgeSources).mockResolvedValue({
    sources: [],
    enabled: true,
    facet_fields: [
      { field: "component", types: ["keyword"] },
      { field: "team", types: ["keyword"] },
    ],
  } as KnowledgeSourceList);
});
afterEach(() => {
  cleanup();
  vi.clearAllMocks();
  useStore.setState({ identity: null });
});

describe("DerivedRuleDialog", () => {
  it("adds a rule of the steps and facet chosen", async () => {
    const { closed, saved } = open(null);
    await userEvent.type(screen.getByLabelText("Name"), "fix_scope");
    await userEvent.click(screen.getByRole("button", { name: "Add step" }));
    await pick("Step 2 relation", "parent_of");
    await pick("Step 2 direction", "In (against it)");
    await userEvent.click(screen.getByRole("checkbox", { name: "Optional" }));
    await pick("Facet to return", "team");
    await userEvent.click(screen.getByRole("button", { name: "Add rule" }));
    await waitFor(() =>
      expect(api.registerDerivedRule).toHaveBeenCalledWith(
        expect.objectContaining(scope),
        "fix_scope",
        {
          path: [
            { relation: "fixes", direction: "out", optional: false },
            { relation: "parent_of", direction: "in", optional: true },
          ],
          project: "team",
        },
        { description: "", status: "accepted" },
      ),
    );
    expect(toast).toHaveBeenCalledWith("Added fix_scope", "ok");
    expect(saved).toHaveBeenCalledTimes(1);
    expect(closed).toHaveBeenCalledTimes(1);
  });

  it("offers None first and the declared facet fields", async () => {
    open(null);
    await userEvent.click(screen.getByLabelText("Facet to return"));
    const options = (await screen.findAllByRole("dialog")).at(-1) as HTMLElement;
    await within(options).findByText("team");
    expect(options.textContent).toMatch(/None.*component.*team/);
  });

  it("offers at most the deployment's limit of steps", async () => {
    open(null, 2);
    const add = screen.getByRole("button", { name: "Add step" });
    expect(screen.getByText("Path (1 of at most 2 steps)")).toBeInTheDocument();
    await userEvent.click(add);
    expect(screen.getByText("Path (2 of at most 2 steps)")).toBeInTheDocument();
    expect(add).toBeDisabled();
  });

  // Fails if an edit is saved over a rule changed since it was listed.
  it("edits a stored rule under its name, keeping its description and status, over its digest", async () => {
    const sha256 = "a".repeat(64);
    open({ ...STORED, sha256 });
    expect(screen.queryByLabelText("Name")).toBeNull();
    await userEvent.click(screen.getByRole("button", { name: "Remove step 2" }));
    await userEvent.click(screen.getByRole("button", { name: "Save" }));
    await waitFor(() =>
      expect(api.registerDerivedRule).toHaveBeenCalledWith(
        expect.objectContaining(scope),
        "fix_scope",
        { path: [{ relation: "fixes", direction: "out", optional: false }], project: "component" },
        { description: "Issues a change reaches.", status: "accepted", sha256 },
      ),
    );
  });

  // Fails if a rule changed since it was listed is not read again: each retry would send the
  // same digest and be refused.
  it("re-reads the rules and says who changed one an edit was refused over", async () => {
    vi.mocked(api.registerDerivedRule).mockRejectedValueOnce(
      new ApiError({
        status: 409,
        message: "changed",
        detail: {
          reason: "ontology_entry_moved",
          current_sha256: "b".repeat(64),
          changed_by: "lee@example.com",
          changed_at: "2026-11-03T09:00:00Z",
        },
      }),
    );
    const { closed, saved } = open({ ...STORED, sha256: "a".repeat(64) });
    await userEvent.click(screen.getByRole("button", { name: "Save" }));
    await waitFor(() => expect(saved).toHaveBeenCalledTimes(1));
    expect(closed).toHaveBeenCalledTimes(1);
    expect(toast).toHaveBeenCalledWith(
      expect.stringMatching(/^lee@example\.com changed fix_scope .+, after this list was read; try again/),
      "info",
    );
  });

  it("keeps a stored path past the limit whole and names the steps past it", async () => {
    open(STORED, 1);
    expect(screen.getByLabelText("Step 2 relation")).toBeInTheDocument();
    expect(
      screen.getByText("Step 2 is past this deployment's limit of 1 step: reads skip this rule until it is removed."),
    ).toBeInTheDocument();
    await userEvent.click(screen.getByRole("button", { name: "Remove step 2" }));
    expect(screen.queryByText(/past this deployment's limit/)).toBeNull();
    await userEvent.click(screen.getByRole("button", { name: "Save" }));
    await waitFor(() =>
      expect(api.registerDerivedRule).toHaveBeenCalledWith(
        expect.objectContaining(scope),
        "fix_scope",
        { path: [{ relation: "fixes", direction: "out", optional: false }], project: "component" },
        { description: "Issues a change reaches.", status: "accepted" },
      ),
    );
    expect(pastLimit(4, 2)).toBe(
      "Steps 3 to 4 are past this deployment's limit of 2 steps: reads skip this rule until they are removed.",
    );
  });

  it("shows a refusal under the field it names", async () => {
    const refused = (field: string, message: string) =>
      new ApiError({ status: 422, message, detail: { field, reason: "r" } });
    vi.mocked(api.registerDerivedRule).mockRejectedValueOnce(
      refused("derived.project", "Not registered: derived.project names no facet field."),
    );
    open(STORED);
    await userEvent.click(screen.getByRole("button", { name: "Save" }));
    expect(await screen.findByText("Not registered: derived.project names no facet field.")).toBeInTheDocument();
    expect(refusalOf(refused("derived.path[1].relation", "no such relation"))).toEqual({
      step: { index: 1, text: "no such relation" },
    });
    expect(refusalOf(refused("name", "taken"))).toEqual({ name: "taken" });
    expect(refusalOf(refused("derived.path", "too long"))).toEqual({ steps: "too long" });
    expect(refusalOf(refused("", "other"))).toEqual({ line: "other" });
  });
});
