#!/usr/bin/env bun
// Per-turn latency table for Fish Live Voice (`yuwp-tts serve --realtime`) from its log.
//
//   scripts/realtime_turn_report.ts [log]   (default ~/Library/Logs/yuwp-realtime.log)
//
// Reads the `[realtime] turn-summary {json}` lines: one per user turn, every stage in ms from the
// true end of the user's speech (the end of the turn's last voiced audio on the socket's
// audio-arrival clock). Prints one row per turn and the median of each column. A log from before
// `turn-summary` is rebuilt from its `stage:` / `draft stages:` / `turn stages:` lines instead, with
// offsets from `speech_stopped` (the commit), and the fields that format lacks are named.
// `caption_completed` and `caption_final_*` are absent from a turn when the user started the next
// turn before its caption completed: the late caption no longer matches the logged turn.

import { readFileSync } from "node:fs";
import { homedir } from "node:os";
import { join } from "node:path";

type Row = Record<string, number | string | undefined>;

const path = process.argv[2] ?? join(homedir(), "Library/Logs/yuwp-realtime.log");
const lines = readFileSync(path, "utf8").split("\n");

/** Column, header. Derived columns: `pi_own` (Pi's own time, from the function_call_output to
 * `[Pi says]`) and `caption_short` (words the caption gained after the commit). */
const columns: [string, string][] = [
  ["turn", "turn"],
  ["speech_start", "start"],
  ["atd_eager", "eager"],
  ["atd_end", "end"],
  ["drafts_discarded", "disc"],
  ["first_token", "tok1"],
  ["think_tokens", "think"],
  ["first_spoken", "spoken"],
  ["tts_first_byte", "tts1"],
  ["first_audio", "audio1"],
  ["playout_end", "playout"],
  ["delegate_sent", "deleg"],
  ["tool_output", "toolout"],
  ["pi_says_received", "pisays"],
  ["pi_own", "pi_own"],
  ["pi_first_audio", "piaudio"],
  ["caption_first", "cap1"],
  ["caption_last_before_commit", "caplast"],
  ["caption_completed", "capdone"],
  ["caption_commit_words", "capw@end"],
  ["caption_final_words", "capw"],
  ["caption_short", "cap-"],
  ["backchannels", "bc"],
  ["barge_in", "barge"],
  ["cancelled", "cancelled"],
];

function summaries(): Row[] {
  const rows: Row[] = [];
  for (const line of lines) {
    const at = line.indexOf("turn-summary {");
    if (at < 0) continue;
    let row: Row;
    try {
      row = JSON.parse(line.slice(at + "turn-summary ".length));
    } catch {
      continue;
    }
    if (Array.isArray(row.cancelled)) row.cancelled = (row.cancelled as unknown as string[]).join("+");
    const num = (key: string) => (typeof row[key] === "number" ? (row[key] as number) : undefined);
    const toolOutput = num("tool_output");
    const piSays = num("pi_says_received");
    if (toolOutput !== undefined && piSays !== undefined) row.pi_own = piSays - toolOutput;
    const atEnd = num("caption_commit_words");
    const final = num("caption_final_words");
    if (atEnd !== undefined && final !== undefined) row.caption_short = final - atEnd;
    rows.push(row);
  }
  return rows;
}

/** The `stage:` lines of a log written before `turn-summary`, in ms from each turn's commit. */
function legacy(): Row[] {
  type Stages = Record<string, number>;
  type Turn = { eager?: number; commit?: number; discarded: number; backchannels: number; pending?: Stages; responses: Stages[]; audio: number[] };
  const turns: Turn[] = [];
  let turn: Turn | undefined;
  let tools = 0;
  let cancelled = false;
  const open = () => {
    if (!turn || turn.commit !== undefined) {
      turn = { discarded: 0, backchannels: 0, responses: [], audio: [] };
      turns.push(turn);
    }
    return turn;
  };
  for (const line of lines) {
    let m: RegExpMatchArray | null;
    if ((m = line.match(/stage: atd_eager=([\d.]+)/))) {
      open().eager = Number(m[1]);
    } else if (line.includes("stage: draft_discarded=")) {
      if (turn && turn.commit === undefined) {
        turn.discarded++;
        turn.pending = undefined;
      }
    } else if ((m = line.match(/stage: speech_stopped=([\d.]+) draft=(\d)/))) {
      const t = open();
      t.commit = Number(m[1]);
      if (m[2] === "1" && t.pending) t.responses.push(t.pending);
    } else if ((m = line.match(/\] (draft|turn): .*\((\w+)\); .*; (\d+) tool calls;/))) {
      cancelled = m[2] === "cancelled";
      tools = Number(m[3]);
    } else if ((m = line.match(/\] (draft|turn) stages: (.*)/))) {
      const stages: Stages = { tools };
      for (const pair of m[2].split(" ")) {
        const [key, value] = pair.split("=");
        stages[key] = Number(value);
      }
      if (!turn || cancelled) continue;
      if (turn.commit === undefined) {
        if (m[1] === "draft") turn.pending = stages;
      } else {
        turn.responses.push(stages);
      }
    } else if ((m = line.match(/stage: first_socket_audio=([\d.]+)/))) {
      if (turn?.commit !== undefined) turn.audio.push(Number(m[1]));
    } else if (/atd: <\|user_backchannel\|> .*\(playing\)/.test(line)) {
      if (turn?.commit !== undefined) turn.backchannels++;
    }
  }
  return turns
    .filter((t) => t.commit !== undefined)
    .map((t, index) => {
      const ref = t.commit as number;
      const off = (value?: number) => (value === undefined || value < 0 ? undefined : Math.round(value - ref));
      const reply = t.responses[0];
      const pi = reply?.tools ? t.responses[1] : undefined;
      return {
        turn: index + 1,
        atd_eager: off(t.eager),
        atd_end: 0,
        drafts_discarded: t.discarded,
        first_token: off(reply?.first_token),
        think_tokens: reply?.think_tokens,
        first_spoken: off(reply?.first_spoken),
        tts_first_byte: off(reply?.tts_first_byte),
        first_audio: reply && reply.tts_first_byte >= 0 ? off(t.audio[0]) : undefined,
        pi_first_audio: off(pi?.tts_first_byte),
        backchannels: t.backchannels,
      };
    });
}

function median(values: number[]): number | undefined {
  if (values.length === 0) return undefined;
  const sorted = [...values].sort((a, b) => a - b);
  const mid = Math.floor(sorted.length / 2);
  return sorted.length % 2 ? sorted[mid] : Math.round((sorted[mid - 1] + sorted[mid]) / 2);
}

/** Prints `title` over the table: what the offsets are measured from. */
function print(rows: Row[], title: string) {
  const shown = columns.filter(([key]) => rows.some((row) => row[key] !== undefined));
  const cell = (value: unknown) => (value === undefined ? "-" : String(value));
  const medians: Row = { turn: "median" };
  for (const [key] of shown) {
    if (key === "turn") continue;
    const values = rows.map((row) => row[key]).filter((v): v is number => typeof v === "number");
    if (values.length) medians[key] = median(values);
  }
  const table = [shown.map(([, header]) => header), ...[...rows, medians].map((row) => shown.map(([key]) => cell(row[key])))];
  const widths = shown.map((_, i) => Math.max(...table.map((r) => r[i].length)));
  console.log(title);
  for (const [i, r] of table.entries()) {
    console.log(r.map((c, j) => c.padStart(widths[j])).join("  "));
    if (i === 0 || i === table.length - 2) console.log(widths.map((w) => "-".repeat(w)).join("  "));
  }
  return shown.map(([key]) => key);
}

const rows = summaries();
if (rows.length > 0) {
  console.log(`${path}: ${rows.length} turns (${[...new Set(rows.map((r) => r.speech))].join(", ")} voice)\n`);
  const shown = print(rows, "ms from the true end of speech");
  if (["caption_first", "caption_completed"].some((key) => shown.includes(key))) {
    console.log(
      "\ncapdone, capw and cap- are '-' when the user started the next turn before the caption completed.",
    );
  }
} else {
  const old = legacy();
  if (old.length === 0) {
    console.log(`${path}: no turn-summary or stage lines`);
    process.exit(1);
  }
  console.log(`${path}: no turn-summary lines (log from before them); ${old.length} turns rebuilt from stage lines.\n`);
  const shown = print(old, "ms from speech_stopped (the commit), not true end of speech");
  const missing = columns.map(([key]) => key).filter((key) => !shown.includes(key));
  console.log(`\nNot in this log format: speech_end_at (true end of speech), ${missing.join(", ")}.`);
}
