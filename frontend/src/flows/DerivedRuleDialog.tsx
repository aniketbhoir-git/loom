import { useId, useState } from "react";
import { Button } from "@clickhouse/click-ui/Button";
import { Checkbox } from "@clickhouse/click-ui/Checkbox";
import { Select } from "@clickhouse/click-ui/Select";
import { TextField } from "@clickhouse/click-ui/TextField";
import { listKnowledgeSources } from "../api/knowledgeSources";
import {
  DERIVED_PATH_DEFAULT,
  registerDerivedRule,
  termMoved,
  type DerivedStep,
  type OntologyEntry,
  type OntologyStatus,
} from "../api/structure";
import { Modal, ModalFooter } from "../components/ui/Modal";
import { Alert } from "../components/ui";
import { fieldError } from "../components/ui/fieldError";
import { toast } from "../components/Toast";
import { ApiError } from "../lib/errors";
import { humanizeError } from "../lib/errorWords";
import { useAbortableEffect, useMounted } from "../lib/hooks";
import { useIdentity } from "../lib/state";
import { movedWords } from "../views/structure/MovedNotice";

// The facet choice that projects nothing; a facet field is a lower_snake name, never this.
const NO_FACET = "-";
const DIRECTIONS: readonly [DerivedStep["direction"], string][] = [
  ["out", "Out (along it)"],
  ["in", "In (against it)"],
];

/** Where a refusal shows: under the field it names, else on the dialog's line. */
interface Refused {
  name?: string;
  facet?: string;
  steps?: string;
  step?: { index: number; text: string };
  line?: string;
}

/** A 422's message under the field its `field` names: the name, a step, the path or the
 *  facet; any other refusal on the dialog's line. */
export function refusalOf(e: unknown): Refused {
  if (!(e instanceof ApiError) || e.status !== 422) return { line: humanizeError(e) };
  const text = e.serverMessage || humanizeError(e);
  const field = typeof e.detail.field === "string" ? e.detail.field : "";
  const step = /^derived\.path\[(\d+)\]/.exec(field);
  if (field === "name") return { name: text };
  if (field === "derived.project") return { facet: text };
  if (step) return { step: { index: Number(step[1]), text } };
  if (field === "derived.path" || field === "derived") return { steps: text };
  return { line: text };
}

/** The line naming a path's steps past the deployment's limit; null within it. */
export function pastLimit(steps: number, most: number): string | null {
  if (steps <= most) return null;
  const which = steps === most + 1 ? `Step ${steps} is` : `Steps ${most + 1} to ${steps} are`;
  const them = steps === most + 1 ? "it is" : "they are";
  const limit = most === 1 ? "1 step" : `${most} steps`;
  return `${which} past this deployment's limit of ${limit}: reads skip this rule until ${them} removed.`;
}

/**
 * Add or edit a derived rule: a relation computed at read from a path of stored relations.
 * The name (a new rule's only), up to `maxPath` steps, each an accepted relation with its
 * direction and, after the first, whether the path may end before it, and the facet field
 * of the linked items to return, read from the namespace's sources, None first. An edit of
 * a retired rule stores it accepted again. A stored path longer than `maxPath` is shown
 * whole, with a line naming the steps past the limit, until the admin removes them. An
 * edit of a rule changed since the list was read says who changed it and re-reads the list.
 */
export function DerivedRuleDialog({
  rule,
  relations,
  maxPath,
  onClose,
  onSaved,
}: {
  /** The rule edited; null for a new one. */
  rule: OntologyEntry | null;
  /** The accepted relations a step may follow. */
  relations: readonly string[];
  /** The most steps a path may have; null from a server a release behind. */
  maxPath: number | null;
  onClose: () => void;
  onSaved: () => void;
}) {
  const identity = useIdentity();
  const mounted = useMounted();
  const id = useId();
  const most = maxPath ?? DERIVED_PATH_DEFAULT;
  const [name, setName] = useState(rule?.name ?? "");
  const [steps, setSteps] = useState<DerivedStep[]>(
    () => rule?.derived?.path ?? [{ relation: relations[0] ?? "", direction: "out", optional: false }],
  );
  const over = pastLimit(steps.length, most);
  const [facet, setFacet] = useState(rule?.derived?.project || NO_FACET);
  const [facets, setFacets] = useState<string[] | null>(null);
  const [refused, setRefused] = useState<Refused>({});
  const [busy, setBusy] = useState(false);
  useAbortableEffect(
    async (signal, live) => {
      try {
        const list = await listKnowledgeSources(identity, { signal });
        if (live()) setFacets((list.facet_fields ?? []).map((f) => f.field));
      } catch {
        // The picker then offers None and the stored facet; the save checks the field.
        if (live()) setFacets([]);
      }
    },
    [identity.org, identity.namespace],
  );
  const facetChoices = [...new Set([...(facets ?? []), ...(facet === NO_FACET ? [] : [facet])])].sort();
  const choices = [...new Set([...relations, ...steps.map((s) => s.relation).filter(Boolean)])];
  const edit = (i: number, change: Partial<DerivedStep>) => {
    setSteps((all) => all.map((s, j) => (j === i ? { ...s, ...change } : s)));
    setRefused({});
  };

  const save = async () => {
    if (busy) return;
    const trimmed = name.trim();
    if (!trimmed) return setRefused({ name: "Enter a name." });
    if (steps.some((s) => !s.relation)) return setRefused({ steps: "Choose a relation for each step." });
    setBusy(true);
    setRefused({});
    const status: OntologyStatus = rule && rule.status !== "tombstoned" ? rule.status : "accepted";
    try {
      await registerDerivedRule(
        identity,
        trimmed,
        { path: steps, project: facet === NO_FACET ? "" : facet },
        { description: rule?.description ?? "", status, sha256: rule?.sha256 },
      );
      if (!mounted.current) return;
      toast(rule ? `Saved ${trimmed}` : `Added ${trimmed}`, "ok");
      onSaved();
      onClose();
    } catch (e) {
      if (!mounted.current) return;
      // Changed since the list was read: a retry would send the same digest, so the list is
      // read again and an Edit opens the rule as it stands now.
      const moved = termMoved(e);
      if (!moved) return setRefused(refusalOf(e));
      toast(movedWords("ui.structure.moved_row", moved, trimmed), "info");
      onSaved();
      onClose();
    } finally {
      if (mounted.current) setBusy(false);
    }
  };

  return (
    <Modal
      open
      onOpenChange={(open) => !open && !busy && onClose()}
      title={rule ? `Edit derived rule · ${rule.name}` : "Add derived rule"}
      className="w-full max-w-[560px]"
    >
      <form
        onSubmit={(event) => {
          event.preventDefault();
          void save();
        }}
      >
        <div className="space-y-4">
          <p id={`${id}help`} className="m-0 text-sm text-text-muted">
            Links are computed at each read from the path below, from the item read to the linked item. Nothing is
            stored.
          </p>
          {!rule && (
            <TextField
              id={`${id}name`}
              label="Name"
              value={name}
              onChange={(value: string) => {
                setName(value);
                setRefused({});
              }}
              {...fieldError(`${id}name-error`, refused.name)}
              disabled={busy}
            />
          )}
          <fieldset className="m-0 space-y-3 border-0 p-0" aria-describedby={refused.steps ? `${id}steps-error` : ""}>
            <legend className="text-sm font-medium">
              Path ({steps.length} of at most {most} steps)
            </legend>
            {steps.map((s, i) => (
              // A step has no identity of its own: its place in the path is what it is.
              <div key={i} className="flex flex-wrap items-end gap-2">
                <div className="w-48">
                  <Select
                    value={s.relation}
                    onSelect={(v) => edit(i, { relation: v })}
                    triggerProps={{ "aria-label": `Step ${i + 1} relation` }}
                    disabled={busy}
                  >
                    {choices.map((r) => (
                      <Select.Item key={r} value={r}>
                        {r}
                      </Select.Item>
                    ))}
                  </Select>
                </div>
                <div className="w-40">
                  <Select
                    value={s.direction}
                    onSelect={(v) => edit(i, { direction: v as DerivedStep["direction"] })}
                    triggerProps={{ "aria-label": `Step ${i + 1} direction` }}
                    disabled={busy}
                  >
                    {DIRECTIONS.map(([value, label]) => (
                      <Select.Item key={value} value={value}>
                        {label}
                      </Select.Item>
                    ))}
                  </Select>
                </div>
                {i > 0 && (
                  <Checkbox
                    label="Optional"
                    checked={s.optional}
                    onCheckedChange={(checked) => edit(i, { optional: checked === true })}
                    disabled={busy}
                  />
                )}
                {i > 0 && (
                  <Button
                    type="secondary"
                    htmlType="button"
                    aria-label={`Remove step ${i + 1}`}
                    onClick={() => {
                      setSteps((all) => all.filter((_, j) => j !== i));
                      setRefused({});
                    }}
                    disabled={busy}
                  >
                    Remove
                  </Button>
                )}
                {refused.step?.index === i && (
                  <p id={`${id}step-error`} role="alert" className="m-0 w-full text-xs text-danger">
                    {refused.step.text}
                  </p>
                )}
              </div>
            ))}
            {over && (
              <p id={`${id}steps-over`} className="m-0 text-xs text-warn">
                {over}
              </p>
            )}
            <Button
              type="secondary"
              htmlType="button"
              iconLeft="plus"
              disabled={busy || steps.length >= most}
              onClick={() => {
                setSteps((all) => [...all, { relation: relations[0] ?? "", direction: "out", optional: false }]);
                setRefused({});
              }}
            >
              Add step
            </Button>
            {refused.steps && (
              <p id={`${id}steps-error`} role="alert" className="m-0 text-xs text-danger">
                {refused.steps}
              </p>
            )}
          </fieldset>
          <div className="w-64">
            <Select
              value={facet}
              onSelect={(v) => {
                setFacet(v);
                setRefused({});
              }}
              id={`${id}facet`}
              label="Facet to return"
              disabled={busy}
            >
              <Select.Item value={NO_FACET}>None</Select.Item>
              {facetChoices.map((f) => (
                <Select.Item key={f} value={f}>
                  {f}
                </Select.Item>
              ))}
            </Select>
            {refused.facet && (
              <p id={`${id}facet-error`} role="alert" className="m-0 mt-1 text-xs text-danger">
                {refused.facet}
              </p>
            )}
          </div>
          {refused.line && <Alert role="alert" state="danger" text={refused.line} />}
        </div>
        <ModalFooter>
          <Button type="secondary" htmlType="button" onClick={onClose} disabled={busy}>
            Cancel
          </Button>
          <Button type="primary" htmlType="submit" disabled={busy} loading={busy}>
            {rule ? "Save" : "Add rule"}
          </Button>
        </ModalFooter>
      </form>
    </Modal>
  );
}
