#!/usr/bin/env bun
// Soak a `yuwp-tts serve --transport http` process and fail if its memory footprint keeps growing.
//
// MLX keeps freed GPU buffers in a cache that counts toward the process footprint (vmmap's
// "IOAccelerator (graphics)"), so RSS alone misses it. This harness reads `footprint` and the
// server's `/v1/info` `memory` counters after each request. Prompts vary in length so freed
// buffers rarely match a later request's sizes, which is what made the cache grow.
//
//   scripts/tts_memory_soak.ts                       # Drama 3 8-bit, voice elena, port 7948
//   TTS_MODEL=<Qwen3-TTS-12Hz-1.7B-Base snapshot dir> scripts/tts_memory_soak.ts
//
// Env: TTS_BIN, TTS_MODEL, TTS_VOICE, TTS_PORT, TTS_ITERATIONS, TTS_MAX_IDLE_GROWTH_MB,
// TTS_MAX_IDLE_CACHE_MB.

import { spawn, spawnSync } from "node:child_process";
import { existsSync } from "node:fs";
import { join, resolve } from "node:path";

const repo = resolve(import.meta.dir, "..");
const bin = expandHome(process.env.TTS_BIN || join(repo, ".build/out/Products/Release/yuwp-tts"));
const model = expandHome(process.env.TTS_MODEL || "~/Library/Application Support/Yuwp/models/drama3-mlx-8bit");
const voice = process.env.TTS_VOICE || "elena";
const port = Number(process.env.TTS_PORT || 7948);
const iterations = Number(process.env.TTS_ITERATIONS || 12);
const maxIdleGrowthMB = Number(process.env.TTS_MAX_IDLE_GROWTH_MB || 1024);
const maxIdleCacheMB = Number(process.env.TTS_MAX_IDLE_CACHE_MB || 256);
const base = `http://127.0.0.1:${port}`;

const sentences = [
  "Okay.",
  "The build finished, and every test passed on the first try.",
  "I checked the logs, the memory graph, and the request timings; nothing looks out of place.",
  "Short answer: yes.",
  "Before we land this, I want to rerun the soak with a few more requests, because one clean run is not proof.",
  "Done.",
  "The server now returns its cached GPU buffers after every request, so the idle footprint should stay near the model weights.",
  "Three, two, one.",
];
const formats = ["wav", "pcm", "ndjson"] as const;

if (!existsSync(bin)) throw new Error(`missing ${bin}; build yuwp-tts release first`);
if (await fetch(`${base}/v1/info`).then(() => true, () => false)) throw new Error(`port ${port} is already in use`);

const child = spawn(bin, ["serve", "--transport", "http", "--host", "127.0.0.1", "--port", String(port), "--model", model, "--voice", voice], {
  stdio: ["ignore", "inherit", "inherit"],
});
const exited = new Promise<number | null>((done) => child.on("exit", done));
const failures: string[] = [];
try {
  await waitForReady();
  const loaded = await sample("loaded");
  const rows = [loaded];
  for (let i = 0; i < iterations; i++) {
    const text = sentences[i % sentences.length] + (i >= sentences.length ? " " + sentences[(i * 3) % sentences.length] : "");
    const format = formats[i % formats.length];
    const started = performance.now();
    await speak(text, format);
    rows.push(await sample(`${i + 1}:${format}:${text.length}ch`, (performance.now() - started) / 1000));
  }
  console.table(rows.map((row) => ({
    request: row.label,
    seconds: row.seconds?.toFixed(1) ?? "",
    footprint_gb: gb(row.footprint),
    active_gb: gb(row.memory.active_bytes),
    cache_gb: gb(row.memory.cache_bytes),
    peak_gb: gb(row.memory.peak_bytes),
  })));

  const first = rows[1];
  const last = rows[rows.length - 1];
  const maxFootprint = Math.max(...rows.slice(1).map((row) => row.footprint));
  metric("footprint_loaded_mb", mb(loaded.footprint));
  metric("footprint_after_first_mb", mb(first.footprint));
  metric("footprint_after_last_mb", mb(last.footprint));
  metric("footprint_idle_max_mb", mb(maxFootprint));
  metric("active_growth_mb", mb(last.memory.active_bytes - first.memory.active_bytes));
  metric("idle_cache_max_mb", mb(Math.max(...rows.slice(1).map((row) => row.memory.cache_bytes))));
  metric("idle_growth_mb", mb(maxFootprint - first.footprint));

  if (mb(maxFootprint - first.footprint) > maxIdleGrowthMB) failures.push(`idle footprint grew ${mb(maxFootprint - first.footprint).toFixed(0)} MB after the first request`);
  for (const row of rows.slice(1)) {
    if (mb(row.memory.cache_bytes) > maxIdleCacheMB) failures.push(`${row.label}: ${mb(row.memory.cache_bytes).toFixed(0)} MB of MLX cache held while idle`);
  }
} finally {
  child.kill("SIGTERM");
  await exited;
}
if (failures.length) {
  console.error(failures.map((failure) => `FAIL ${failure}`).join("\n"));
  process.exit(1);
}
console.log("PASS footprint stayed bounded");

async function waitForReady() {
  const deadline = Date.now() + 600_000;
  while (Date.now() < deadline) {
    if (child.exitCode !== null) throw new Error(`server exited with ${child.exitCode}`);
    const info = await fetch(`${base}/v1/info`).then((r) => r.json(), () => null);
    if (info?.status === "ready") return;
    await Bun.sleep(1000);
  }
  throw new Error("server did not become ready");
}

async function speak(input: string, format: (typeof formats)[number]) {
  const path = format === "ndjson" ? "/v1/audio/speech/stream" : "/v1/audio/speech";
  const body: Record<string, unknown> = { input, voice };
  if (format !== "ndjson") body.response_format = format;
  const response = await fetch(base + path, { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify(body) });
  const bytes = new Uint8Array(await response.arrayBuffer());
  if (!response.ok) throw new Error(`${path} ${format} -> ${response.status}: ${new TextDecoder().decode(bytes)}`);
  if (format === "ndjson") {
    const events = new TextDecoder().decode(bytes).trim().split("\n").map((line) => JSON.parse(line));
    const error = events.find((event) => event.event === "error");
    if (error) throw new Error(`stream error: ${error.error}`);
    if (!events.some((event) => event.event === "done")) throw new Error("stream ended without done");
  } else if (bytes.length < 4096) {
    throw new Error(`${format} response too short: ${bytes.length} bytes`);
  }
}

async function sample(label: string, seconds?: number) {
  const info = await fetch(`${base}/v1/info`).then((r) => r.json());
  if (!info.memory) throw new Error("/v1/info has no memory counters; is this binary current?");
  return { label, seconds, footprint: footprintBytes(child.pid!), memory: info.memory };
}

function footprintBytes(pid: number): number {
  const result = spawnSync("footprint", ["-p", String(pid), "-f", "bytes", "--noCategories"], { encoding: "utf8" });
  const match = result.stdout.match(/Footprint:\s+(\d+)\s+B/);
  if (!match) throw new Error(`footprint failed: ${result.stderr || result.stdout}`);
  return Number(match[1]);
}

function mb(bytes: number) { return bytes / 1024 / 1024; }
function gb(bytes: number) { return (bytes / 1024 ** 3).toFixed(2); }
function metric(name: string, value: number) { console.log(`METRIC ${name}=${value.toFixed(1)}`); }
function expandHome(value: string) { return value.startsWith("~/") ? join(process.env.HOME || "", value.slice(2)) : value; }
