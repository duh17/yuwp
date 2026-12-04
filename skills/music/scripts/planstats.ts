#!/usr/bin/env bun
// Score a YuE2 ABC plan during a seed sweep: length, literal repetition, and section shape.
// Usage: bun planstats.ts <score.abc> [more.abc ...]
// Prints one JSON object per line, so a sweep is one pipe into jq.

import { readFileSync } from "node:fs";

const NOTE = /(?:\^\^|__|\^|_|=)?[A-Ga-g][,']*/g;
const NOTE_WITH_LENGTH = /(?:\^\^|__|\^|_|=)?[A-Ga-g][,']*(\d+(?:\/\d+)?)?/g;
const REST_WITH_LENGTH = /[zx](\d+(?:\/\d+)?)?/g;

const lengthOf = (value?: string): number => {
  if (!value) return 1;
  const [num, den] = value.split("/");
  return Number(num) / (den ? Number(den) : 1);
};

const fraction = (value: string, fallback: number): number => {
  const [num, den] = value.split("/").map(Number);
  return num && den ? num / den : fallback;
};

/** Quarter notes in one music line. Z rests count by measures; everything else by its L unit. */
function quarters(line: string, meter: number, unit: number): number {
  let total = 0;
  for (const part of line.split("|")) {
    const token = part.trim();
    if (!token) continue;
    const fullBar = /^Z(\d*)$/.exec(token);
    if (fullBar) {
      total += meter * Number(fullBar[1] || 1);
      continue;
    }
    for (const match of token.matchAll(NOTE_WITH_LENGTH)) total += lengthOf(match[1]) * unit;
    for (const match of token.matchAll(REST_WITH_LENGTH)) total += lengthOf(match[1]) * unit;
  }
  return total;
}

const countNotes = (line: string): number => (line.match(NOTE) ?? []).length;

for (const file of process.argv.slice(2)) {
  const lines = readFileSync(file, "utf8").split("\n").map((line) => line.trim());
  const header = (key: string) =>
    lines.find((line) => line.startsWith(`${key}:`))?.slice(key.length + 1).trim() ?? "?";

  let unit = fraction(header("L"), 1 / 8) * 4; // quarter notes per L unit
  let meter = fraction(header("M"), 1) * 4; // quarter notes per bar
  let bpm = Number(/=\s*(\d+(?:\.\d+)?)/.exec(header("Q"))?.[1] ?? 0);
  const initialMeter = meter;

  let voice: "Vocal" | "Ins" | null = null;
  const quartersByVoice = { Vocal: 0, Ins: 0 };
  const secondsByVoice = { Vocal: 0, Ins: 0 };
  const notesByVoice = { Vocal: 0, Ins: 0 };
  const musicLines: string[] = [];
  type Section = { name: string; vocalQuarters: number; insQuarters: number; vocalNotes: number; insNotes: number };
  const sections: Section[] = [];
  let section: Section = { name: "(head)", vocalQuarters: 0, insQuarters: 0, vocalNotes: 0, insNotes: 0 };

  for (const line of lines) {
    if (!line) continue;
    if (line.startsWith("%")) {
      if (section.vocalQuarters > 0 || section.insQuarters > 0) sections.push(section);
      section = {
        name: line.replace(/^%+\s*/, "").trim() || "(untitled)",
        vocalQuarters: 0,
        insQuarters: 0,
        vocalNotes: 0,
        insNotes: 0,
      };
      continue;
    }
    if (/^[A-Za-z]:/.test(line)) {
      if (line.startsWith("M:")) meter = fraction(line.slice(2).trim(), 1) * 4;
      if (line.startsWith("L:")) unit = fraction(line.slice(2).trim(), 1 / 8) * 4;
      if (line.startsWith("Q:")) bpm = Number(/=\s*(\d+(?:\.\d+)?)/.exec(line)?.[1] ?? bpm);
      const match = /^V:\s*(Vocal|Ins)\b/.exec(line);
      if (match) voice = match[1] as "Vocal" | "Ins";
      continue;
    }
    if (!voice) continue;

    const music = line.replace(/"[^"]*"/g, "").replace(/\[[A-Za-z]:[^\]]*\]/g, "").replace(/%.*$/, "");
    const lineQuarters = quarters(music, meter, unit);
    const lineNotes = countNotes(music);
    quartersByVoice[voice] += lineQuarters;
    secondsByVoice[voice] += bpm ? (lineQuarters / bpm) * 60 : 0;
    notesByVoice[voice] += lineNotes;
    if (voice === "Vocal") {
      section.vocalQuarters += lineQuarters;
      section.vocalNotes += lineNotes;
    } else {
      section.insQuarters += lineQuarters;
      section.insNotes += lineNotes;
    }
    musicLines.push(line);
  }
  if (section.vocalQuarters > 0 || section.insQuarters > 0) sections.push(section);

  const duration = Math.max(quartersByVoice.Vocal, quartersByVoice.Ins);
  const seconds = Math.max(secondsByVoice.Vocal, secondsByVoice.Ins);
  const counts = new Map<string, number>();
  for (const line of musicLines) counts.set(line, (counts.get(line) ?? 0) + 1);
  const repeats = musicLines.length - counts.size;

  console.log(
    JSON.stringify({
      file: file.split("/").slice(-2).join("/"),
      key: header("K"),
      meter: header("M"),
      unit: header("L"),
      bpm,
      bars: Number((duration / initialMeter).toFixed(1)),
      duration_quarters: Number(duration.toFixed(2)),
      nominal_seconds: Number(seconds.toFixed(1)),
      last_line_ends_barline: musicLines.at(-1)?.endsWith("|") ?? false,
      music_lines: musicLines.length,
      distinct_lines: counts.size,
      repeated_line_occurrences: repeats,
      repetition_ratio: Number((repeats / Math.max(1, musicLines.length)).toFixed(2)),
      worst_repeats: [...counts.entries()]
        .filter(([, n]) => n > 1)
        .sort((a, b) => b[1] - a[1])
        .slice(0, 2)
        .map(([line, n]) => ({ n, line: line.slice(0, 48) })),
      vocal_notes: notesByVoice.Vocal,
      ins_notes: notesByVoice.Ins,
      voice_quarters: {
        vocal: Number(quartersByVoice.Vocal.toFixed(2)),
        ins: Number(quartersByVoice.Ins.toFixed(2)),
      },
      sections: sections.map((s) => {
        const sectionQuarters = Math.max(s.vocalQuarters, s.insQuarters);
        return {
          name: s.name,
          bars: Number((sectionQuarters / initialMeter).toFixed(1)),
          quarters: Number(sectionQuarters.toFixed(2)),
          vocal_notes: s.vocalNotes,
          ins_notes: s.insNotes,
        };
      }),
    }),
  );
}
