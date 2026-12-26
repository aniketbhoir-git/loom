#!/usr/bin/env node
// loom-prompt-rows — UserPromptSubmit. The lines a bug report gets from three
// memory rows of the checkout's repository: one test cost line, under it at
// most two command conventions lines, and under those one command cost line.
// It needs the memory plane alone, so
// the lines go to a session whose code pointers are off (LOOM_PROMPT_PACK=off),
// to one in a mode without the code plane and to one in a checkout no index
// holds. LOOM_PROMPT_CONTEXT=off (the install option `prompt_context`) stops
// them, and so does LOOM_TEST_REPORT=off (the option `test_report`).
//
// A bug report is a prompt the pointer hook (hooks/loom-prompt-pack.mjs) would,
// with LOOM_PROMPT_PLAN not `compact`, search and ask the listwise pick for
// (`codeLookup` and `pickAsked` in lib/prompt-pack.mjs): twelve words or more,
// or a word such as `error` or `crash`, in a prompt that is no named question,
// no slash command and none of the prompts that hook skips. The prompt's text
// is read here and sent nowhere. A row is read by its key, which names the
// repository by the id of the checkout's remote (`resolveScope`): a folder
// outside a checkout has no row, and a checkout with no remote has one only
// where `LOOM_REPO_REMOTE` names a remote. The remote is the one
// `LOOM_REPO_REMOTE` names, where it is set, then the one a cached match of the
// code index names, where one is cached for the checkout, then `upstream`,
// `origin` and the first remote: without the setting, a session with a cached
// match and one without can read different rows in one checkout.
//
// The test cost line, in a session that has the test report, where an earlier
// session stored what a whole run of a slow test file costs in this
// repository (lib/test-cost.mjs): the file, its case count and seconds, the
// seconds of a run filtered with -k, to check a change with -k selections,
// and the shell call timeout a whole run needs where that is over the
// default. A row whose file the checkout does not hold prints nothing.
//
// The command conventions lines, in a Claude Code session on a POSIX host,
// with or without the test report: for each flag that three or more earlier
// sessions in the repository added to a command of a program they had already
// run, the sessions that did, the ones that had it on their first run of the
// program and the ones that ran the program (lib/command-flags.mjs).
//
// The command cost line, in the same sessions: the two costliest kinds of
// shell call that earlier sessions in the repository measured at a minute
// or more, with the seconds each takes and the timeout it may need
// (lib/command-cost.mjs).
//
// Each row is one `memory.get`, and the three are sent together, under the
// session's run (runLabelHeaders), as the hooks' other reads are. The session
// keeps the row it read last, a miss too, with the checkout it was read in: a
// later bug report in that checkout sends no read. A read is waited for no
// longer than the default bound of a prompt that asks the code index for no
// pick (`PROMPT_TIMEOUT_MS`, 2,500 ms), and no longer than a lower
// LOOM_HOOK_TIMEOUT_MS. A read that has not answered by then, or that failed,
// gives no line and keeps nothing: the next bug report asks again. The git
// calls that resolve the checkout's scope come before the first read, in this
// thread and each bounded at 1,500 ms, where no script of the prompt has
// resolved it in the process.
//
// Under Claude Code the launcher (loom-record) joins the lines after the
// pointer block and before the recall, and prints the three as one answer when
// each script has answered or its wait is over.

import {
  gitToplevel,
  planeEnabled,
  promptContextOn,
  readStdinJson,
  requestTimeoutMs,
  resolveScope,
  resolveServerUrl,
  resolveToken,
  runHookMain,
  scheduleExit,
} from "../lib/loom-client.mjs";
import { runLabelHeaders } from "../lib/run-citation.mjs";
import { codeLookup, packPayload, pickAsked, PROMPT_TIMEOUT_MS } from "../lib/prompt-pack.mjs";
import { mayRecall } from "../lib/recall-gate.mjs";
import { stripSwitch } from "../lib/session-switches.mjs";
import { testReportOn } from "../lib/test-report.mjs";

const ENABLED = planeEnabled("memory") && promptContextOn() && testReportOn();
// The library of each row and its function that reads the row and renders its
// lines, in the order the lines are printed. Each reads its own conditions:
// the session's test report, the client and the host.
const ROW_LINES = [
  ["../lib/test-cost.mjs", "costLine"],
  ["../lib/command-flags.mjs", "flagsLine"],
  ["../lib/command-cost.mjs", "commandsLine"],
];

/** The line of one row of the session's repository, or "": the test cost
 *  line (`costLine` in lib/test-cost.mjs), the command conventions lines
 *  (`flagsLine` in lib/command-flags.mjs) or the command cost line
 *  (`commandsLine` in lib/command-cost.mjs). The library is loaded only for a
 *  bug report, whether or not the session has a test report. Never rejects.
 *  `scopeOf` resolves the checkout's scope once for all of them. */
function rowNote([library, line], payload, root, scopeOf, options) {
  return import(library).then((lib) => lib[line](payload.session_id, root, scopeOf, options)).catch(() => "");
}

async function main() {
  if (!ENABLED) {
    scheduleExit(0);
    return;
  }
  const token = resolveToken();
  if (!token) {
    scheduleExit(0);
    return;
  }
  const payload = await readStdinJson();
  if (!mayRecall({ payload, kind: "prompt" }).ok) {
    scheduleExit(0);
    return;
  }
  // Under Codex and the generic wiring the payload still holds the switch line.
  const prompt = stripSwitch(String(payload.prompt || ""));
  if (!payload.session_id || !pickAsked(codeLookup(prompt, token), token)) {
    scheduleExit(0);
    return;
  }
  const cwd = payload.cwd || process.cwd();
  const root = gitToplevel(cwd);
  if (!root) {
    scheduleExit(0);
    return;
  }
  let scope = null;
  const scopeOf = () => (scope ??= resolveScope(cwd));
  // The user's prompt waits on the reads: a line that arrives later helps no one.
  const timeoutMs = Math.min(PROMPT_TIMEOUT_MS, requestTimeoutMs());
  const options = { token, serverUrl: resolveServerUrl(), timeoutMs, headers: runLabelHeaders(payload.session_id) };
  const notes = await Promise.all(ROW_LINES.map((row) => rowNote(row, payload, root, scopeOf, options)));
  scheduleExit(0);
  const context = notes.filter(Boolean).join("\n");
  return context ? packPayload(context) : undefined;
}

runHookMain(main);
