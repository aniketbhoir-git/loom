// The stewardship clients, imported from here rather than through the `api.ts` barrel, so
// they load only with the screens and dialogs that call them.
import { post } from "../api";
import type { Identity, RequestOpts } from "../api";
import { submitReport } from "./reports";

/** What an assignment addresses: a shared memory by its key and agent, a document of the
 *  namespace by its address, or the namespace, whose steward is the fallback for items with
 *  nobody to act. */
export type StewardTarget =
  | { kind: "memory"; key: string; agent: string }
  | { kind: "document"; uri: string }
  | { kind: "namespace" };

/** A target that is an item: it takes a review interval and a review. */
export type ItemTarget = Exclude<StewardTarget, { kind: "namespace" }>;

/** One target as the server reads it now. `state` and `problem` are derived on every read. */
export interface StewardshipItem {
  target_kind: "memory" | "document" | "namespace";
  /** A memory's key, or a document's `source_uri`. */
  target_key: string;
  agent?: string;
  /** An account's subject or `group:<id>`; "" when nobody is named. */
  steward?: string;
  /** The account that should act: the steward, else the fallback steward, else "". */
  responsible?: string;
  /** Days between reviews; 0 for the namespace and for an item not under stewardship. */
  review_every_days?: number;
  /** `<erased>` after its user was erased. */
  assigned_by?: string;
  assigned_at?: string | null;
  state?: string | null;
  problem?: string | null;
  /** When a confirmed review of the current content runs out; null without one. */
  next_review_at?: string | null;
  last_review?: StewardshipReview | null;
  /** A document's text was stored again after its last review and its content hash is the
   *  reviewed one. Absent from a server that does not send it, which reads as false. */
  rewritten_since_review?: boolean;
  /** Open marks on a document target's sections; absent or null for a memory and when the
   *  count was not read. */
  open_marks?: number | null;
  /** A document's open agent drafts, to a writer of its namespace; null or absent otherwise. */
  open_drafts?: number | null;
}

/** What a review says of the content it read. */
export type ReviewResult = "confirmed" | "correction_requested" | "needs_evidence";

/** One recorded review. It carries no content and no hash. */
export interface StewardshipReview {
  /** `<erased>` after its user was erased. */
  reviewed_by: string;
  reviewed_at: string;
  result: string;
  /** A memory version can exceed JavaScript's exact integer range. */
  target_version_text?: string;
  /** A document's revision number, when recorded. */
  target_revision?: number | null;
  /** In a target's history: whether the reviewed content is the content it holds now. */
  of_current_content?: boolean;
}

/** Counts over every item of the namespace, whatever the request's filters. */
export interface StewardshipCounts {
  total?: number;
  by_state?: Record<string, number>;
  by_problem?: Record<string, number>;
  /** Items that have a state and name nobody who can act. */
  nobody_to_act?: number;
}

export interface StewardshipList {
  items?: StewardshipItem[];
  /** The filters matched more items than were asked for. */
  truncated?: boolean;
  counts?: StewardshipCounts;
  fallback_steward?: string;
  fallback_problem?: string | null;
}

export interface StewardshipRead {
  /** False for a target that was never assigned. */
  found: boolean;
  item?: StewardshipItem | null;
  /** The target's newest reviews, newest first. */
  reviews?: StewardshipReview[];
}

type Scope = Pick<Identity, "org" | "namespace">;

function address(id: Scope, target: StewardTarget) {
  const scope = { org: id.org, namespace: id.namespace };
  if (target.kind === "namespace") return { ...scope, target_kind: "namespace" };
  if (target.kind === "document") return { ...scope, target_kind: "document", target_key: target.uri };
  return { ...scope, target_kind: "memory", target_key: target.key, agent: target.agent };
}

/** POST /v1/stewardship.list (viewer): the namespace's items under stewardship, those with a
 *  problem first. The filters run on the server; the counts cover every item. `fields`
 *  narrows each item to the fields named, which every server must know: a server refuses a
 *  field name it does not know. Without it each item is whole. */
export async function listStewardship(
  id: Scope,
  opts: {
    mine: boolean;
    problemsOnly: boolean;
    states?: string[];
    limit: number;
    fields?: readonly (keyof StewardshipItem)[];
  } & RequestOpts,
): Promise<StewardshipList> {
  const body = {
    org: id.org,
    namespace: id.namespace,
    limit: opts.limit,
    mine: opts.mine,
    problems_only: opts.problemsOnly,
    // Empty lists every state.
    state: opts.states ?? [],
    ...(opts.fields ? { fields: opts.fields } : {}),
  };
  return post<StewardshipList>("/v1/stewardship.list", body, opts.signal);
}

/** POST /v1/stewardship.get (viewer): one target's assignment and state. */
export async function getStewardship(
  id: Scope,
  target: StewardTarget,
  opts: RequestOpts = {},
): Promise<StewardshipRead> {
  return post<StewardshipRead>("/v1/stewardship.get", address(id, target), opts.signal);
}

/** POST /v1/stewardship.assign (admin): name the steward, the interval, or both. A field
 *  left out keeps its stored value; an interval of 0 ends stewardship of the item. */
export async function assignStewardship(
  id: Scope,
  target: StewardTarget,
  change: { steward?: string; review_every_days?: number },
): Promise<{ changed: boolean; item?: StewardshipItem | null }> {
  return post("/v1/stewardship.assign", { ...address(id, target), ...change });
}

/** POST /v1/stewardship.review (writer, a signed-in person): record a review of the content
 *  whose hash `sha` is, as `memory.get` served it for a memory and `knowledge.get` for a
 *  document. Other live content answers 409 with the current hash and records nothing. */
export async function reviewStewardship(
  id: Scope,
  target: ItemTarget,
  result: ReviewResult,
  sha: string,
): Promise<{ item: StewardshipItem }> {
  return post("/v1/stewardship.review", { ...address(id, target), result, if_match_sha256: sha });
}

/** What names the write a reviewer read, for a report on it. A memory: its version as the
 *  decimal text `memory.get` served, which a number would round, and its `content_sha256`.
 *  A document: the `doc_id` and revision `knowledge.get` served. The `doc_id` names the
 *  write, which a hash does not: two copies at one address can hold the same text. */
export type ReviewedWrite =
  | { kind: "memory"; version?: string; sha256: string }
  | { kind: "document"; docId: string; revision: number };

/** Report the content a reviewer read as incorrect, in their words, through `submitReport`
 *  (writer). A memory is the shared row a review reads. A target that holds another write
 *  now answers 409 and files nothing; the same words from the same reporter about the same
 *  target answer with the report already filed, in the `state` it is in now: `resolved` or
 *  `dismissed` for one that is closed. */
export async function reportCorrection(
  id: Scope,
  target: ItemTarget,
  read: ReviewedWrite,
  problem: string,
): Promise<{ report_id: string; state: string }> {
  const item =
    target.kind === "document"
      ? { target_kind: target.kind, target_key: target.uri }
      : { target_kind: target.kind, target_key: target.key, agent: target.agent };
  const named =
    read.kind === "document"
      ? { target_doc_id: read.docId, target_version: read.revision }
      : { user_id: "-", session_id: "-", target_version: read.version, target_sha256: read.sha256 };
  return submitReport(id, { ...item, kind: "incorrect", ...named, problem });
}
