#!/usr/bin/env bun
// Drives one speech-to-speech call against a running `yuwp-tts serve` (Drama 3 model) on
// /v1/realtime, sending exactly what Oppi's Live Voice adapter sends (grok-live-voice.ts):
// session.update with binary PCM both ways, a delegate_to_pi tool, `[Pi says]` items and
// response.create with metadata. The mic is simulated: 16 kHz PCM paced in real time, silence
// between the spoken WAVs.
//
//   scripts/realtime_voice_harness.ts --url ws://127.0.0.1:17938/v1/realtime \
//     --question q1.wav --delegate q2.wav --story q3.wav --interrupt q4.wav [--out /tmp/dir]
//
// Steps: (a) question -> spoken reply; (b) delegated request -> delegate_to_pi call ->
// function_call_output, then a `[Pi says]` item + response.create -> spoken; (c) barge-in while
// a long reply plays; (d) the interrupting turn is answered in the same session.
// Each reply's audio is saved as a 24 kHz WAV; numbers go to stdout as JSON.

import { mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";

const args = new Map<string, string>();
for (let i = 2; i < process.argv.length; i += 2) args.set(process.argv[i].replace(/^--/, ""), process.argv[i + 1]);
const url = args.get("url") ?? "ws://127.0.0.1:17938/v1/realtime";
const outDir = args.get("out") ?? "/tmp/yuwp-realtime-harness";
mkdirSync(outDir, { recursive: true });

const INSTRUCTIONS = [
  "You are the voice of Pi, the user's coding agent, on a phone call. Pi does the thinking and the work; you are its ears and mouth.",
  "You cannot see files, sessions, or anything on the computer, and you do not know what Pi knows.",
  'Pass everything the user asks, tells, or wants done to Pi with delegate_to_pi, in the user\'s own words: questions about their work, code, sessions, status, plans, and follow-ups to what Pi said. After you pass something to Pi, say nothing at all: no "okay", no "on it". Pi answers out loud itself. Only answer yourself for a greeting or a pure social reply.',
  "Messages that begin with [Pi says] are Pi talking to the user. Say that text to the user as written, in your voice, without adding to it. Never pass [Pi says] text, or anything else Pi said, to Pi: only the user's own spoken words go to Pi.",
  "You cannot approve permission requests. If Pi is blocked on an approval, tell the user to answer it on screen.",
].join(" ");
const PI_SAYS = "Your latest Oppi session finished the realtime socket work and is waiting for your review.";

function readWav16k(path: string): Int16Array {
  const data = readFileSync(path);
  let offset = 12;
  let rate = 0;
  while (offset + 8 <= data.length) {
    const id = data.toString("ascii", offset, offset + 4);
    const size = data.readUInt32LE(offset + 4);
    if (id === "fmt ") {
      rate = data.readUInt32LE(offset + 12);
      if (data.readUInt16LE(offset + 8) !== 1 || data.readUInt16LE(offset + 10) !== 1 || data.readUInt16LE(offset + 22) !== 16) {
        throw new Error(`${path}: need mono PCM16`);
      }
    }
    if (id === "data") {
      if (rate !== 16_000) throw new Error(`${path}: need 16 kHz, got ${rate}`);
      return new Int16Array(data.buffer.slice(data.byteOffset + offset + 8, data.byteOffset + offset + 8 + size));
    }
    offset += 8 + size + (size % 2);
  }
  throw new Error(`${path}: no data chunk`);
}

function writeWav24k(path: string, chunks: Buffer[]) {
  const pcm = Buffer.concat(chunks);
  const header = Buffer.alloc(44);
  header.write("RIFF", 0);
  header.writeUInt32LE(36 + pcm.length, 4);
  header.write("WAVEfmt ", 8);
  header.writeUInt32LE(16, 16);
  header.writeUInt16LE(1, 20);
  header.writeUInt16LE(1, 22);
  header.writeUInt32LE(24_000, 24);
  header.writeUInt32LE(48_000, 28);
  header.writeUInt16LE(2, 32);
  header.writeUInt16LE(16, 34);
  header.write("data", 36);
  header.writeUInt32LE(pcm.length, 40);
  writeFileSync(path, Buffer.concat([header, pcm]));
}

type Event = { type: string; [key: string]: any };
const t0 = performance.now();
const now = () => performance.now() - t0;
const log: { t: number; type: string; detail?: unknown }[] = [];
const waiters: { match: (e: Event) => boolean; resolve: (e: Event) => void }[] = [];
let audioChunks: Buffer[] = [];
let replyTimes: number[] = [];
let lastAudioAt = 0;
let firstAudioAt = 0;
const allAudioTimes: number[] = [];

const connectStart = now();
const ws = new WebSocket(url);
ws.binaryType = "arraybuffer";
ws.onmessage = (message) => {
  if (typeof message.data !== "string") {
    const chunk = Buffer.from(message.data as ArrayBuffer);
    const t = now();
    if (!firstAudioAt) firstAudioAt = t;
    lastAudioAt = t;
    allAudioTimes.push(t);
    audioChunks.push(chunk);
    replyTimes.push(t);
    return;
  }
  const event = JSON.parse(message.data) as Event;
  log.push({ t: now(), type: event.type, detail: event.type === "error" ? event.error : undefined });
  if (event.type === "error") console.error("server error:", JSON.stringify(event.error));
  for (const waiter of [...waiters]) {
    if (waiter.match(event)) {
      waiters.splice(waiters.indexOf(waiter), 1);
      waiter.resolve(event);
    }
  }
};
function next(type: string, timeoutMs = 120_000, match: (e: Event) => boolean = () => true): Promise<Event> {
  return new Promise((resolve, reject) => {
    const timer = setTimeout(() => reject(new Error(`timed out waiting for ${type}`)), timeoutMs);
    waiters.push({ match: (e) => e.type === type && match(e), resolve: (e) => { clearTimeout(timer); resolve(e); } });
  });
}
const send = (event: Record<string, unknown>) => ws.send(JSON.stringify(event));

await next("session.created", 300_000);
send({
  type: "session.update",
  session: {
    instructions: INSTRUCTIONS,
    turn_detection: { type: "server_vad", silence_duration_ms: 1_500 },
    audio: {
      input: { format: { type: "audio/pcm", rate: 16_000 }, transport: "binary", transcription: { model: "grok-transcribe" } },
      output: { format: { type: "audio/pcm", rate: 24_000 }, transport: "binary" },
    },
    tools: [{
      type: "function",
      name: "delegate_to_pi",
      description: "Pass what the user said to Pi, the coding agent on the user's computer. Pi answers with [Pi says] messages.",
      parameters: {
        type: "object",
        properties: { request: { type: "string", description: "What the user said, in their words, complete enough to stand alone." } },
        required: ["request"],
      },
    }],
  },
});
await next("session.updated");
const readyMs = now() - connectStart;

// The mic: 20 ms frames, real time, silence unless a WAV is queued.
const FRAME = 320;
let queue: Int16Array[] = [];
let speechEndAt = 0;
let sent = 0;
const micStart = performance.now();
const mic = setInterval(() => {
  const due = Math.floor((performance.now() - micStart) / 20);
  while (sent < due) {
    sent += 1;
    let frame = new Int16Array(FRAME);
    const head = queue[0];
    if (head) {
      frame = head.slice(0, FRAME);
      if (frame.length < FRAME) { const padded = new Int16Array(FRAME); padded.set(frame); frame = padded; }
      queue[0] = head.slice(FRAME);
      if (queue[0].length === 0) { queue.shift(); speechEndAt = now(); }
    }
    ws.send(new Uint8Array(frame.buffer));
  }
}, 10);

async function speak(path: string): Promise<number> {
  speechEndAt = 0;
  queue.push(readWav16k(path));
  while (!speechEndAt) await Bun.sleep(5);
  return speechEndAt;
}

function startReply() { audioChunks = []; replyTimes = []; firstAudioAt = 0; }
function saveReply(name: string) {
  const file = join(outDir, `${name}.wav`);
  writeWav24k(file, audioChunks);
  // Playback buffer the reply needs to play without a gap: how far its audio fell behind real time.
  let played = 0;
  let behind = 0;
  audioChunks.forEach((chunk, i) => {
    behind = Math.max(behind, replyTimes[i] - replyTimes[0] - played);
    played += chunk.length / 48;
  });
  return { file, audio_seconds: played / 1_000, needed_buffer_ms: Math.round(behind) };
}
const ms = (x: number) => Math.round(x);
const results: Record<string, unknown> = { url, ready_ms: ms(readyMs) };

// (a) a question, answered out loud.
{
  startReply();
  const done = next("response.done");
  const stopped = next("input_audio_buffer.speech_stopped");
  const end = await speak(args.get("question")!);
  const stoppedAt = (await stopped, now());
  const response = await done;
  results.a_question = {
    status: response.response.status,
    speech_end_to_speech_stopped_ms: ms(stoppedAt - end),
    speech_end_to_first_audio_ms: firstAudioAt ? ms(firstAudioAt - end) : null,
    speech_stopped_to_first_audio_ms: firstAudioAt ? ms(firstAudioAt - stoppedAt) : null,
    ...saveReply("a-question"),
  };
}

// (b) a request that must go to Pi.
{
  startReply();
  const call = next("response.function_call_arguments.done");
  const done = next("response.done");
  const end = await speak(args.get("delegate")!);
  const response = await done;
  const fc = await Promise.race([call, Bun.sleep(1).then(() => undefined)]);
  const callAt = log.find((e) => e.type === "response.function_call_arguments.done" && e.t > end)?.t;
  results.b_delegate = {
    status: response.response.status,
    function_call: fc ? { name: fc.name, arguments: fc.arguments } : null,
    speech_end_to_function_call_ms: callAt ? ms(callAt - end) : null,
    audio_seconds_while_delegating: audioChunks.reduce((n, c) => n + c.length, 0) / 48_000,
  };
  if (fc) {
    send({ type: "conversation.item.create", item: { type: "function_call_output", call_id: fc.call_id,
      output: JSON.stringify({ status: "delegated", note: "Pi has it and answers out loud itself. Say nothing." }) } });
  }
  await Bun.sleep(1_000);
  startReply();
  const created = next("response.created");
  const piDone = next("response.done");
  const askedAt = now();
  send({ type: "conversation.item.create", item: { type: "message", role: "user", content: [{ type: "input_text", text: `[Pi says] ${PI_SAYS}` }] } });
  send({ type: "response.create", response: { metadata: { oppi_source: "pi_update", oppi_response: "oppi-response-1" } } });
  const createdEvent = await created;
  const piResponse = await piDone;
  results.b_pi_says = {
    status: piResponse.response.status,
    metadata_echoed: createdEvent.response?.metadata?.oppi_response === "oppi-response-1",
    create_to_first_audio_ms: firstAudioAt ? ms(firstAudioAt - askedAt) : null,
    expected_text: PI_SAYS,
    ...saveReply("b-pi-says"),
  };
}

// (c) barge-in while a long reply plays, then (d) the interrupting turn gets its own answer.
{
  startReply();
  const firstDone = next("response.done");
  await speak(args.get("story")!);
  while (!firstAudioAt) await Bun.sleep(5);
  await Bun.sleep(2_000);
  const before = saveReply("c-story-before-barge-in");
  const bargeStarted = next("input_audio_buffer.speech_started");
  queue.push(readWav16k(args.get("interrupt")!));
  speechEndAt = 0;
  const started = await bargeStarted;
  const startedAt = now();
  const cancelled = await firstDone;
  const afterBargeIn = allAudioTimes.filter((t) => t > startedAt).length;
  const lastBefore = allAudioTimes.filter((t) => t <= startedAt).pop() ?? 0;
  results.c_barge_in = {
    story_audio_seconds_before: before.audio_seconds,
    response_status: cancelled.response.status,
    audio_frames_after_speech_started: afterBargeIn,
    last_audio_frame_before_speech_started_ms: ms(startedAt - lastBefore),
    speech_started_to_response_done_ms: ms((log.find((e) => e.type === "response.done" && e.t >= startedAt)?.t ?? startedAt) - startedAt),
    item: started.item_id,
  };
  while (!speechEndAt) await Bun.sleep(5);
  const end = speechEndAt;
  startReply();
  const done = await next("response.done", 120_000, (e) => e.response?.status !== "cancelled");
  results.d_second_turn = {
    status: done.response.status,
    speech_end_to_first_audio_ms: firstAudioAt ? ms(firstAudioAt - end) : null,
    ...saveReply("d-after-barge-in"),
  };
}

clearInterval(mic);
ws.close();
results.events = log.map((e) => `${ms(e.t)} ${e.type}`);
console.log(JSON.stringify(results, null, 2));
process.exit(0);
