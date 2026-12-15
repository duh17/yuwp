#!/usr/bin/env bun
// Drives speech-to-speech calls against a running `yuwp-tts serve --realtime` on
// /v1/realtime, sending exactly what Oppi's Live Voice adapter sends (grok-live-voice.ts):
// session.update with binary PCM both ways, a top-level voice, a delegate_to_pi tool,
// `[Pi says]` items and response.create with metadata. The mic is simulated: 16 kHz PCM paced
// in real time, silence between the spoken WAVs.
//
//   scripts/realtime_voice_harness.ts --url ws://127.0.0.1:17939/v1/realtime \
//     --question q1.wav --delegate q2.wav --story q3.wav --interrupt q4.wav \
//     [--voice <saved voice>] [--short a.wav,b.wav,...] [--server-log <file>] [--out /tmp/dir] [--no-captions 1]
//     [--only-short 1] [--cutoff cut-a.wav,full-b.wav,...] [--tts-url http://127.0.0.1:17937]
//     [--backchannel uh-huh.wav]
//
// Steps: (a) question -> spoken reply; (b) delegated request -> delegate_to_pi call ->
// function_call_output, then a `[Pi says]` item + response.create -> spoken; (c) barge-in while
// a long reply plays; (d) the interrupting turn is answered in the same session; (e) a
// `[Pi says]` item sent while the user is still talking, then response.create after the turn's reply; (f) a barge-in on a reply still waiting
// for the GPU (a long speech job holds it), then the new turn at once; (g) a browser upgrade from
// another origin is refused; (h) with --short, a call of many short turns: first audio per turn,
// and with --server-log the server's memory footprint and reply prefill per turn; (i) with
// --cutoff, clips with a pause mid-thought (`cut-*`) or a finished sentence (`full-*`), each
// followed by silence: commits before the speech ended (a reply cut in), cancelled replies,
// drafts the server discarded, and first audio after the true end; (j) with --backchannel, in a
// call of its own: the story question, a backchannel while its reply plays (the reply must go
// on), then the interrupt clip as a barge-in (the reply must stop). --only-short skips (a)-(g).
// Turns in (a) and (h) also report their live captions (input_audio_transcription.updated /
// .completed): the text, what showed before the turn's commit, and when it arrived.
// Each reply's audio is saved as a 24 kHz WAV; numbers go to stdout as JSON.

import { mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";

const args = new Map<string, string>();
for (let i = 2; i < process.argv.length; i += 2) args.set(process.argv[i].replace(/^--/, ""), process.argv[i + 1]);
const url = args.get("url") ?? "ws://127.0.0.1:17939/v1/realtime";
const outDir = args.get("out") ?? "/tmp/yuwp-realtime-harness";
const voice = args.get("voice");
/** Leaves out `transcription`, so the server runs no live captions (a latency baseline). */
const captions = !args.has("no-captions");
mkdirSync(outDir, { recursive: true });

const INSTRUCTIONS = [
  "You are the voice of Pi, the user's coding agent, on a phone call. Pi does the thinking and the work; you are its ears and mouth.",
  "You cannot see files, sessions, or anything on the computer, and you do not know what Pi knows.",
  'Pass everything the user asks, tells, or wants done to Pi with delegate_to_pi, in the user\'s own words: questions about their work, code, sessions, status, plans, and follow-ups to what Pi said. After you pass something to Pi, say nothing at all: no "okay", no "on it". Pi answers out loud itself. Only answer yourself for a greeting or a pure social reply.',
  "Messages that begin with [Pi says] are Pi talking to the user. Say that text to the user as written, in your voice, without adding to it. Never pass [Pi says] text, or anything else Pi said, to Pi: only the user's own spoken words go to Pi.",
  "You cannot approve permission requests. If Pi is blocked on an approval, tell the user to answer it on screen.",
].join(" ");
const PI_SAYS = "Your latest Oppi session finished the realtime socket work and is waiting for your review.";
const PI_SAYS_MID = "The build passed and all tests are green.";
const TOOL = {
  type: "function",
  name: "delegate_to_pi",
  description: "Pass what the user said to Pi, the coding agent on the user's computer. Pi answers with [Pi says] messages.",
  parameters: {
    type: "object",
    properties: { request: { type: "string", description: "What the user said, in their words, complete enough to stand alone." } },
    required: ["request"],
  },
};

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
/** One user item's captions, in harness time. */
type Caption = { firstUpdateAt?: number; live?: string; updates: number; committedAt?: number; shownAtCommit?: string; completedAt?: number; transcript?: string };
const t0 = performance.now();
const now = () => performance.now() - t0;
const ms = (x: number) => Math.round(x);

/** One socket: its events, reply audio and simulated mic. */
class Call {
  ws: WebSocket;
  log: { t: number; type: string; detail?: unknown }[] = [];
  errors: unknown[] = [];
  private waiters: { match: (e: Event) => boolean; resolve: (e: Event) => void }[] = [];
  audioChunks: Buffer[] = [];
  replyTimes: number[] = [];
  firstAudioAt = 0;
  allAudioTimes: number[] = [];
  transcript = "";
  captions = new Map<string, Caption>();
  private queue: Int16Array[] = [];
  /** When the queued WAV's first frame went out. */
  speechStartAt = 0;
  speechEndAt = 0;
  /** Wall clock (epoch ms) when the last queued WAV's last frame went out. */
  speechEndEpoch = 0;
  private mic?: ReturnType<typeof setInterval>;

  constructor(readonly name: string) {
    this.ws = new WebSocket(url);
    this.ws.binaryType = "arraybuffer";
    this.ws.onmessage = (message) => {
      if (typeof message.data !== "string") {
        const t = now();
        if (!this.firstAudioAt) this.firstAudioAt = t;
        this.allAudioTimes.push(t);
        this.audioChunks.push(Buffer.from(message.data as ArrayBuffer));
        this.replyTimes.push(t);
        return;
      }
      const event = JSON.parse(message.data) as Event;
      this.log.push({ t: now(), type: event.type, detail: event.type === "error" ? event.error : event.type === "response.done" ? event.response?.status : undefined });
      if (event.type === "error") {
        this.errors.push(event.error);
        console.error(`${name} server error:`, JSON.stringify(event.error));
      }
      if (event.type === "response.output_audio_transcript.delta") this.transcript += event.delta;
      this.noteCaption(event);
      for (const waiter of [...this.waiters]) {
        if (waiter.match(event)) {
          this.waiters.splice(this.waiters.indexOf(waiter), 1);
          waiter.resolve(event);
        }
      }
    };
  }

  next(type: string, timeoutMs = 120_000, match: (e: Event) => boolean = () => true): Promise<Event> {
    return new Promise((resolve, reject) => {
      const timer = setTimeout(() => reject(new Error(`${this.name}: timed out waiting for ${type}`)), timeoutMs);
      this.waiters.push({ match: (e) => e.type === type && match(e), resolve: (e) => { clearTimeout(timer); resolve(e); } });
    });
  }

  send(event: Record<string, unknown>) { this.ws.send(JSON.stringify(event)); }

  private noteCaption(event: Event) {
    const t = now();
    const caption = (item: string) => {
      let c = this.captions.get(item);
      if (!c) this.captions.set(item, (c = { updates: 0 }));
      return c;
    };
    if (event.type === "conversation.item.input_audio_transcription.updated") {
      const c = caption(event.item_id);
      c.firstUpdateAt ??= t;
      c.updates += 1;
      c.live = event.transcript;
    } else if (event.type === "conversation.item.input_audio_transcription.completed") {
      const c = caption(event.item_id);
      c.completedAt = t;
      c.transcript = event.transcript;
    } else if (event.type === "input_audio_buffer.committed") {
      // Oppi shows an item's captions only until its commit.
      const c = caption(event.item_id);
      c.committedAt = t;
      c.shownAtCommit = c.live ?? "";
    }
  }

  /** The item's captions once its transcript completed (or 15 s passed), timed from the speech. */
  async captionReport(item: string, speechStart: number, speechEnd: number) {
    const deadline = now() + (captions ? 15_000 : 0);
    while (!this.captions.get(item)?.completedAt && now() < deadline) await Bun.sleep(20);
    const c = this.captions.get(item);
    if (!c) return { caption: null };
    return {
      caption: c.transcript ?? null,
      caption_shown_at_commit: c.shownAtCommit ?? null,
      caption_updates: c.updates,
      speech_start_to_first_caption_ms: c.firstUpdateAt ? ms(c.firstUpdateAt - speechStart) : null,
      speech_end_to_first_caption_ms: c.firstUpdateAt ? ms(c.firstUpdateAt - speechEnd) : null,
      speech_end_to_caption_completed_ms: c.completedAt ? ms(c.completedAt - speechEnd) : null,
      commit_to_caption_completed_ms: c.completedAt && c.committedAt ? ms(c.completedAt - c.committedAt) : null,
    };
  }

  /** 20 ms frames in real time, silence unless a WAV is queued. */
  startMic() {
    const frameSize = 320;
    let sent = 0;
    const micStart = performance.now();
    this.mic = setInterval(() => {
      const due = Math.floor((performance.now() - micStart) / 20);
      while (sent < due) {
        sent += 1;
        let frame = new Int16Array(frameSize);
        const head = this.queue[0];
        if (head) {
          if (!this.speechStartAt) this.speechStartAt = now();
          frame = head.slice(0, frameSize);
          if (frame.length < frameSize) { const padded = new Int16Array(frameSize); padded.set(frame); frame = padded; }
          this.queue[0] = head.slice(frameSize);
          if (this.queue[0].length === 0) {
            this.queue.shift();
            this.speechEndAt = now();
            this.speechEndEpoch = performance.timeOrigin + performance.now();
          }
        }
        this.ws.send(new Uint8Array(frame.buffer));
      }
    }, 10);
  }

  /** Queues a WAV; resolves when its last frame went out. */
  async speak(path: string): Promise<number> {
    this.queueSpeech(path);
    while (!this.speechEndAt) await Bun.sleep(5);
    return this.speechEndAt;
  }

  queueSpeech(path: string) {
    this.speechStartAt = 0;
    this.speechEndAt = 0;
    this.queue.push(readWav16k(path));
  }

  startReply() { this.audioChunks = []; this.replyTimes = []; this.firstAudioAt = 0; this.transcript = ""; }

  saveReply(file: string) {
    const path = join(outDir, `${file}.wav`);
    writeWav24k(path, this.audioChunks);
    // Playback buffer the reply needs to play without a gap: how far its audio fell behind real time.
    let played = 0;
    let behind = 0;
    this.audioChunks.forEach((chunk, i) => {
      behind = Math.max(behind, this.replyTimes[i] - this.replyTimes[0] - played);
      played += chunk.length / 48;
    });
    return { file: path, audio_seconds: played / 1_000, needed_buffer_ms: Math.round(behind) };
  }

  close() {
    if (this.mic) clearInterval(this.mic);
    this.ws.close();
  }
}

/** Opens a call and applies Oppi's session.update; resolves once it is applied. */
async function open(name: string, session: Record<string, unknown>): Promise<{ call: Call; readyMs: number; updated: Event }> {
  const start = now();
  const call = new Call(name);
  await call.next("session.created", 300_000);
  call.send({ type: "session.update", session });
  const updated = await call.next("session.updated");
  return { call, readyMs: now() - start, updated };
}

function oppiSession(instructions: string, tools: unknown[]) {
  return {
    instructions,
    ...(voice ? { voice } : {}),
    turn_detection: { type: "server_vad", silence_duration_ms: 1_500 },
    audio: {
      input: { format: { type: "audio/pcm", rate: 16_000 }, transport: "binary", ...(captions ? { transcription: { model: "grok-transcribe" } } : {}) },
      output: { format: { type: "audio/pcm", rate: 24_000 }, transport: "binary" },
    },
    tools,
  };
}

/** The HTTP status a browser upgrade from `origin` gets. */
async function upgradeStatus(origin: string): Promise<string> {
  const target = new URL(url.replace(/^ws/, "http"));
  return await new Promise((resolve, reject) => {
    let text = "";
    Bun.connect({
      hostname: target.hostname,
      port: Number(target.port),
      socket: {
        open(socket) {
          socket.write(`GET ${target.pathname} HTTP/1.1\r\nHost: ${target.host}\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n`
            + `Sec-WebSocket-Version: 13\r\nSec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\nOrigin: ${origin}\r\n\r\n`); // RFC 6455 sample nonce gitleaks:allow
        },
        data(socket, data) {
          text += data.toString();
          if (text.includes("\r\n")) { resolve(text.split("\r\n")[0]); socket.end(); }
        },
        error(_, error) { reject(error); },
        close() { if (!text) resolve("closed without an answer"); },
      },
    }).catch(reject);
  });
}

const results: Record<string, unknown> = { url };

if (!args.has("only-short")) {
// (g) a page from another origin cannot open the socket.
results.g_cross_origin_upgrade = await upgradeStatus("https://evil.example");

const { call, readyMs, updated } = await open("main", oppiSession(INSTRUCTIONS, [TOOL]));
results.ready_ms = ms(readyMs);
results.f_top_level_voice = { sent: voice ?? null, effective: updated.session?.audio?.output?.voice ?? null };
call.startMic();

// (a) a question, answered out loud.
{
  call.startReply();
  const done = call.next("response.done");
  const stopped = call.next("input_audio_buffer.speech_stopped");
  const started = call.next("input_audio_buffer.speech_started");
  const end = await call.speak(args.get("question")!);
  const speechStart = call.speechStartAt;
  const stoppedAt = (await stopped, now());
  const response = await done;
  results.a_question = {
    ...(await call.captionReport((await started).item_id, speechStart, end - trailingSilenceMs(args.get("question")!))),
    status: response.response.status,
    transcript: call.transcript,
    speech_end_to_speech_stopped_ms: ms(stoppedAt - end),
    speech_end_to_first_audio_ms: call.firstAudioAt ? ms(call.firstAudioAt - end) : null,
    speech_stopped_to_first_audio_ms: call.firstAudioAt ? ms(call.firstAudioAt - stoppedAt) : null,
    ...call.saveReply("a-question"),
  };
}

// (b) a request that must go to Pi.
{
  call.startReply();
  const fcCall = call.next("response.function_call_arguments.done");
  const done = call.next("response.done");
  const end = await call.speak(args.get("delegate")!);
  const response = await done;
  const fc = await Promise.race([fcCall, Bun.sleep(1).then(() => undefined)]);
  const callAt = call.log.find((e) => e.type === "response.function_call_arguments.done" && e.t > end)?.t;
  results.b_delegate = {
    status: response.response.status,
    function_call: fc ? { name: fc.name, arguments: fc.arguments } : null,
    speech_end_to_function_call_ms: callAt ? ms(callAt - end) : null,
    audio_seconds_while_delegating: call.audioChunks.reduce((n, c) => n + c.length, 0) / 48_000,
  };
  if (fc) {
    call.send({ type: "conversation.item.create", item: { type: "function_call_output", call_id: fc.call_id,
      output: JSON.stringify({ status: "delegated", note: "Pi has it and answers out loud itself. Say nothing." }) } });
  }
  await Bun.sleep(1_000);
  call.startReply();
  const created = call.next("response.created");
  const piDone = call.next("response.done");
  const askedAt = now();
  call.send({ type: "conversation.item.create", item: { type: "message", role: "user", content: [{ type: "input_text", text: `[Pi says] ${PI_SAYS}` }] } });
  call.send({ type: "response.create", response: { metadata: { oppi_source: "pi_update", oppi_response: "oppi-response-1" } } });
  const createdEvent = await created;
  const piResponse = await piDone;
  results.b_pi_says = {
    status: piResponse.response.status,
    metadata_echoed: createdEvent.response?.metadata?.oppi_response === "oppi-response-1",
    create_to_first_audio_ms: call.firstAudioAt ? ms(call.firstAudioAt - askedAt) : null,
    expected_text: PI_SAYS,
    transcript: call.transcript,
    ...call.saveReply("b-pi-says"),
  };
}

// (c) barge-in while a long reply plays, then (d) the interrupting turn gets its own answer.
{
  call.startReply();
  const firstDone = call.next("response.done");
  await call.speak(args.get("story")!);
  // A model that passes the story to Pi says nothing: give up on the barge-in after a minute.
  const storyDeadline = now() + 60_000;
  while (!call.firstAudioAt && now() < storyDeadline) await Bun.sleep(5);
  await Bun.sleep(2_000);
  const before = call.saveReply("c-story-before-barge-in");
  const bargeStarted = call.next("input_audio_buffer.speech_started");
  call.queueSpeech(args.get("interrupt")!);
  const started = await bargeStarted;
  const startedAt = now();
  const cancelled = await firstDone;
  const afterBargeIn = call.allAudioTimes.filter((t) => t > startedAt).length;
  const lastBefore = call.allAudioTimes.filter((t) => t <= startedAt).pop() ?? 0;
  results.c_barge_in = {
    story_audio_seconds_before: before.audio_seconds,
    response_status: cancelled.response.status,
    audio_frames_after_speech_started: afterBargeIn,
    last_audio_frame_before_speech_started_ms: ms(startedAt - lastBefore),
    speech_started_to_response_done_ms: ms((call.log.find((e) => e.type === "response.done" && e.t >= startedAt)?.t ?? startedAt) - startedAt),
    item: started.item_id,
  };
  while (!call.speechEndAt) await Bun.sleep(5);
  const end = call.speechEndAt;
  call.startReply();
  const done = await call.next("response.done", 120_000, (e) => e.response?.status !== "cancelled");
  results.d_second_turn = {
    status: done.response.status,
    transcript: call.transcript,
    speech_end_to_first_audio_ms: call.firstAudioAt ? ms(call.firstAudioAt - end) : null,
    ...call.saveReply("d-after-barge-in"),
  };
}

// (e) Pi's update arrives while the user is still talking: the turn's reply answers the user, and
// the update waits for the response.create Oppi sends after that reply, which says it.
{
  call.startReply();
  const errorsBefore = call.errors.length;
  const started = call.next("input_audio_buffer.speech_started");
  const done = call.next("response.done", 120_000, (e) => e.response?.status !== "cancelled");
  call.queueSpeech(args.get("question")!);
  await started;
  call.send({ type: "conversation.item.create", item: { type: "message", role: "user", content: [{ type: "input_text", text: `[Pi says] ${PI_SAYS_MID}` }] } });
  const response = await done;
  const turnReply = { status: response.response.status, transcript: call.transcript, ...call.saveReply("e-turn-reply") };
  call.startReply();
  const relayDone = call.next("response.done", 120_000);
  call.send({ type: "response.create", response: { metadata: { oppi_source: "pi_update", oppi_response: "oppi-response-2" } } });
  const relay = await relayDone;
  results.e_pi_says_mid_speech = {
    turn_reply: turnReply,
    status: relay.response.status,
    errors: call.errors.slice(errorsBefore),
    expected_text: PI_SAYS_MID,
    transcript: call.transcript,
    function_calls: relay.response.output.filter((o: any) => o.type === "function_call").map((o: any) => o.arguments),
    ...call.saveReply("e-pi-says-mid-speech"),
  };
}

// (f) barge-in on a reply still waiting for the GPU, then the interrupting turn at once.
{
  // A long /v1/audio/speech job on the TTS server holds its synthesis gate, so the reply's speech waits.
  const story = Array.from({ length: 6 }, () => "The lighthouse keeper climbed the spiral stairs every evening, "
    + "lit the great lamp, and watched the ships pass safely through the narrow channel below the cliffs.").join(" ");
  const otherDone = fetch(`${args.get("tts-url") ?? "http://127.0.0.1:17937"}/v1/audio/speech`, {
    method: "POST", headers: { "content-type": "application/json" },
    body: JSON.stringify({ input: story, ...(voice ? { voice } : {}) }),
  }).then((r) => r.arrayBuffer());
  await Bun.sleep(500);
  const errorsBefore = call.errors.length;
  call.startReply();
  const createdA = call.next("response.created");
  await call.speak(args.get("short-question") ?? args.get("question")!);
  const a = await createdA;
  const aDone = call.next("response.done", 300_000, (e) => e.response?.id === a.response.id);
  const bargeStarted = call.next("input_audio_buffer.speech_started");
  const createdB = call.next("response.created", 30_000, (e) => e.response?.id !== a.response.id);
  call.queueSpeech(args.get("short-interrupt") ?? args.get("interrupt")!);
  await bargeStarted;
  const otherStillSpeaking = !(await Promise.race([otherDone.then(() => true), Bun.sleep(1).then(() => false)]));
  while (!call.speechEndAt) await Bun.sleep(5);
  const end = call.speechEndAt;
  const b = await createdB.catch(() => undefined);
  const bDone = b ? await call.next("response.done", 300_000, (e) => e.response?.id === b.response.id).catch(() => undefined) : undefined;
  await otherDone.catch(() => undefined);
  results.f_barge_in_while_waiting_for_gpu = {
    speech_job_still_running_at_barge_in: otherStillSpeaking,
    errors: call.errors.slice(errorsBefore),
    cut_response_status: (await aDone.catch(() => undefined))?.response.status ?? null,
    new_response_created: Boolean(b),
    new_response_status: bDone?.response.status ?? null,
    transcript: call.transcript,
    speech_end_to_first_audio_ms: call.firstAudioAt && call.firstAudioAt > end ? ms(call.firstAudioAt - end) : null,
  };
}

call.close();
results.events = call.log.map((e) => `${ms(e.t)} ${e.type}`);
}

// (h) many short turns in one call, once per --short-silence (Oppi's 1500 ms by default).
/** Milliseconds of near-silence at the end of a WAV: the true end of speech is that much earlier. */
function trailingSilenceMs(path: string): number {
  const pcm = readWav16k(path);
  let last = pcm.length - 1;
  while (last > 0 && Math.abs(pcm[last]) < 300) last -= 1;
  return (pcm.length - 1 - last) / 16;
}
const median = (values: number[]) => {
  const sorted = values.filter((v) => Number.isFinite(v)).sort((a, b) => a - b);
  if (!sorted.length) return null;
  const mid = Math.floor(sorted.length / 2);
  return Math.round(sorted.length % 2 ? sorted[mid] : (sorted[mid - 1] + sorted[mid]) / 2);
};
/** The server log written since byte offset `from`, and the new offset. */
function serverLines(path: string, from: number): { text: string; end: number } {
  const all = readFileSync(path);
  return { text: all.subarray(from).toString("utf8"), end: all.length };
}
const shorts = args.get("short")?.split(",") ?? [];
const logPath = args.get("server-log");
for (const silence of (args.get("short-silence") ?? "1500").split(",").map(Number)) {
  if (!shorts.length) break;
  await Bun.sleep(1_000);
  const long = (await open(`long-${silence}`, { ...oppiSession("You are a friendly voice assistant. Answer every question in one short sentence.", []),
    turn_detection: { type: "server_vad", silence_duration_ms: silence } })).call;
  long.startMic();
  const turns: Record<string, any>[] = [];
  let logOffset = logPath ? readFileSync(logPath).length : 0;
  for (const [index, wav] of shorts.entries()) {
    long.startReply();
    const done = long.next("response.done", 120_000, (e) => e.response?.status !== "cancelled");
    const started = long.next("input_audio_buffer.speech_started");
    const end = await long.speak(wav);
    const speechStart = long.speechStartAt;
    const speechEnd = long.speechEndEpoch - trailingSilenceMs(wav);
    const response = await done;
    const turn: Record<string, any> = {
      turn: index + 1,
      status: response.response.status,
      client_first_audio_ms: long.firstAudioAt ? ms(long.firstAudioAt - end + trailingSilenceMs(wav)) : null,
      transcript: long.transcript,
      wav,
      ...(await long.captionReport((await started).item_id, speechStart, end - trailingSilenceMs(wav))),
    };
    if (logPath) {
      await Bun.sleep(50);
      const { text, end: next } = serverLines(logPath, logOffset);
      logOffset = next;
      // A discarded draft logs its stages too: the committed reply's are the last ones.
      const value = (key: string) => Number([...text.matchAll(new RegExp(`${key}=(-?[\\d.]+)`, "g"))].pop()?.[1] ?? NaN);
      const at = (key: string) => { const v = value(key); return v > 0 ? Math.round(v - speechEnd) : NaN; };
      const drafted = value("draft") === 1;
      Object.assign(turn, {
        s1_turn_end_decision_ms: at("speech_stopped"),
        s1_atd_eager_ms: drafted ? at("atd_eager") : NaN,
        drafts_discarded: [...text.matchAll(/draft_discarded=/g)].length,
        committed_draft: drafted,
        s2_final_block_done_ms: at("final_block_done"),
        s2_reply_prefill_done_ms: at("reply_prefill_done"),
        s3_first_think_token_ms: at("first_token"),
        s4_think_tokens: value("think_tokens"),
        s4_think_end_ms: at("think_end"),
        s4_first_spoken_token_ms: at("first_spoken"),
        s5_first_sentence_to_tts_ms: at("first_sentence"),
        s6_tts_first_byte_ms: at("tts_first_byte"),
        s6_tts_ttfb_ms: Math.round(value("tts_first_byte") - value("first_sentence")),
        s7_first_socket_audio_ms: at("first_socket_audio"),
        atd_decision_lag_max_ms: Number([...text.matchAll(/decision lag mean [\d.]+ ms, max ([\d.]+) ms/g)].pop()?.[1] ?? NaN),
        decode_tok_s: Number([...text.matchAll(/tokens at ([\d.]+) tok\/s/g)].pop()?.[1] ?? NaN),
        reply_prefill_tokens: Number([...text.matchAll(/reply prefill (\d+) tokens/g)].pop()?.[1] ?? NaN),
        footprint_gb: Number([...text.matchAll(/footprint ([\d.]+) GB/g)].pop()?.[1] ?? NaN),
      });
    }
    turns.push(turn);
  }
  long.close();
  const keys = Object.keys(turns[0] ?? {}).filter((k) => typeof turns[0][k] === "number" && k !== "turn");
  results[`h_short_turns_silence_${silence}`] = {
    errors: long.errors,
    medians: Object.fromEntries(keys.map((k) => [k, median(turns.map((t) => t[k]))])),
    turns,
  };
}

// (i) cut-offs: does a pause mid-thought end the turn before the user finished?
const cutoffs = args.get("cutoff")?.split(",") ?? [];
for (const silence of (args.get("short-silence") ?? "1500").split(",").map(Number)) {
  if (!cutoffs.length) break;
  await Bun.sleep(1_000);
  const cut = (await open(`cutoff-${silence}`, { ...oppiSession("You are a friendly voice assistant. Answer every question in one short sentence.", []),
    turn_detection: { type: "server_vad", silence_duration_ms: silence } })).call;
  cut.startMic();
  const clips: Record<string, any>[] = [];
  let logOffset = logPath ? readFileSync(logPath).length : 0;
  for (const wav of cutoffs) {
    const from = cut.log.length;
    const end = await cut.speak(wav);
    const speechStart = cut.speechStartAt;
    const trueEnd = end - trailingSilenceMs(wav);
    // The answer to the whole clip: created after the clip's last commit, and not cancelled.
    const deadline = now() + 60_000;
    let answered: { created?: number; done?: number } = {};
    while (now() < deadline) {
      const events = cut.log.slice(from);
      const lastCommit = events.filter((e) => e.type === "input_audio_buffer.committed").pop()?.t ?? Infinity;
      const created = events.find((e) => e.type === "response.created" && e.t >= lastCommit)?.t;
      const done = created === undefined ? undefined : cut.log.find((e, i) => i >= from && e.type === "response.done" && e.t >= created)?.t;
      if (created !== undefined && done !== undefined && now() > trueEnd + 3_000) { answered = { created, done }; break; }
      await Bun.sleep(20);
    }
    await Bun.sleep(1_500);
    const events = cut.log.slice(from);
    const clip: Record<string, any> = {
      wav,
      complete: /full-/.test(wav),
      commits_before_speech_end: events.filter((e) => e.type === "input_audio_buffer.committed" && e.t < trueEnd).length,
      commits: events.filter((e) => e.type === "input_audio_buffer.committed").length,
      cancelled_replies: events.filter((e) => e.type === "response.done" && e.detail === "cancelled").length,
      first_audio_after_speech_end_ms: answered.created
        ? (() => { const t = cut.allAudioTimes.find((x) => x >= answered.created!); return t ? ms(t - trueEnd) : null; })()
        : null,
      transcript: cut.transcript,
    };
    cut.transcript = "";
    if (logPath) {
      const { text, end: next } = serverLines(logPath, logOffset);
      logOffset = next;
      clip.drafts_discarded = [...text.matchAll(/draft_discarded=/g)].length;
      clip.atd_events = [...text.matchAll(/atd: <\|(\w+)\|>/g)].map((m) => m[1]).join(" ");
    }
    clip.cut_mid_thought = clip.commits_before_speech_end > 0;
    clips.push(clip);
  }
  cut.close();
  results[`i_cutoffs_silence_${silence}`] = {
    errors: cut.errors,
    cut_mid_thought: clips.filter((c) => !c.complete && c.cut_mid_thought).length,
    mid_thought_clips: clips.filter((c) => !c.complete).length,
    complete_clips_cut: clips.filter((c) => c.complete && c.cut_mid_thought).length,
    drafts_discarded: clips.reduce((n, c) => n + (c.drafts_discarded ?? 0), 0),
    cancelled_replies: clips.reduce((n, c) => n + c.cancelled_replies, 0),
    complete_first_audio_median_ms: median(clips.filter((c) => c.complete).map((c) => c.first_audio_after_speech_end_ms ?? NaN)),
    all_first_audio_median_ms: median(clips.map((c) => c.first_audio_after_speech_end_ms ?? NaN)),
    clips,
  };
}

// (j) over a playing reply: a backchannel leaves it playing, a barge-in stops it.
const backchannel = args.get("backchannel");
if (backchannel) {
  await Bun.sleep(1_000);
  const over = (await open("over-reply", oppiSession("You are a friendly voice assistant. Tell stories when asked.", []))).call;
  over.startMic();
  over.startReply();
  const starts = () => over.log.filter((e) => e.type === "input_audio_buffer.speech_started").length;
  const cancelledAfter = (t: number) => over.log.some((e) => e.type === "response.done" && e.detail === "cancelled" && e.t >= t);
  const firstDone = over.next("response.done", 300_000);
  await over.speak(args.get("story")!);
  const deadline = now() + 60_000;
  while (!over.firstAudioAt && now() < deadline) await Bun.sleep(5);
  await Bun.sleep(1_000);
  const startsBefore = starts();
  const backchannelAt = now();
  const backchannelEnd = await over.speak(backchannel);
  // The ATD decides within a few 320 ms chunks of the backchannel's end.
  await Bun.sleep(2_500);
  const backchannelResult = {
    speech_started_after_backchannel: starts() - startsBefore,
    reply_cancelled_by_backchannel: cancelledAfter(backchannelAt),
    audio_frames_after_backchannel: over.allAudioTimes.filter((t) => t > backchannelEnd).length,
    reply_audio_seconds_by_then: over.audioChunks.reduce((n, c) => n + c.length, 0) / 48_000,
  };
  const bargeStarted = over.next("input_audio_buffer.speech_started");
  over.queueSpeech(args.get("interrupt")!);
  await bargeStarted;
  const startedAt = now();
  const cut = await firstDone;
  results.j_over_reply = {
    errors: over.errors,
    backchannel: backchannelResult,
    barge_in: {
      response_status: cut.response.status,
      audio_frames_after_speech_started: over.allAudioTimes.filter((t) => t > startedAt).length,
      speech_started_to_response_done_ms: ms((over.log.find((e) => e.type === "response.done" && e.t >= startedAt)?.t ?? startedAt) - startedAt),
    },
    transcript: over.transcript,
  };
  over.close();
}

console.log(JSON.stringify(results, null, 2));
process.exit(0);
