#!/usr/bin/env bun
// Scores Fish Live Voice hand-offs: does the Thinker call delegate_to_pi for what belongs to Pi
// and answer the rest itself? Drives a running `yuwp-tts serve --realtime` through Oppi's own
// Live Voice adapter (createFishRealtimeVoice from Oppi's built grok-live-voice.js), so the
// instructions, tool schema, function_call_output and `[Pi says]` items are exactly what a real
// call sends. The mic is simulated: `say` clips (16 kHz PCM16 straight from `say`, never
// resampled) paced in real time, silence between them. After a hand-off the script plays Pi:
// it sends the turn's scripted answer through the adapter's `speak`, as Pi's speak tool would.
// --overlap sends that answer --overlap-delay ms (default 300) after the next turn's
// input_audio_buffer.speech_started instead, as on real calls where Pi answers while the user
// already talks again; every such answer then arrives before that turn's commit.
// Call G cuts into replies while a relay waits: the Pi answer from the turn before goes out at
// the cut turn's first reply audio, and the next clip starts `cutAfter` ms later, a barge-in.
//
//   scripts/fish_delegation_harness.ts --url ws://127.0.0.1:17939/v1/realtime \
//     [--adapter <oppi>/server/dist/.builds/<build>/src/grok-live-voice.js] [--voice zh-male-natural] \
//     [--runs 2] [--only A,C] [--say-voice "Reed (English (US))"] [--say-voice-zh "Reed (Chinese (China mainland))"]
//     [--out /tmp/fish-delegation] [--label before] [--overlap 1] [--overlap-delay 300]
//
// --adapter defaults to Oppi's installed build (dist/current resolved once at start; pin the
// resolved path to compare runs). Clips are cached in <out>/clips. Each run plays every call
// (A-G, 7-9 turns each, a fresh socket per call; E in the owner's style, F in Chinese, G barge-ins
// over a pending relay) and scores each turn:
//   hit         a Pi turn that called delegate_to_pi
//   miss:ack    a Pi turn whose reply was a short acknowledgment (<= 5 words, <= 30 characters) and no call
//   miss:answer a Pi turn Fish answered itself
//   miss:none   a Pi turn with no reply at all (or only a cancelled one)
//   over        a Fish turn that called delegate_to_pi
//   ok          a Fish turn answered without a call
// and each answer Pi sent (a relay):
//   delivered   a later reply of the call says at least 70% of the answer's words
//   repeated    more than one later reply says it
// and for G: whether each relay sent into a cut reply is said exactly once, and each barge-in turn's score.
//   fabricated  a "[Pi says]" line in any reply that is not at least 70% made of one answer Pi had sent
// Per-turn records and the summary go to <out>/<label>-run<N>.json; the summary also to stdout.
// The server's own log says what the wire cannot (the reply's unparsed tool-call markup).

import { mkdirSync, readFileSync, realpathSync, writeFileSync, existsSync } from "node:fs";
import { homedir } from "node:os";
import { join } from "node:path";

const args = new Map<string, string>();
for (let i = 2; i < process.argv.length; i += 2) args.set(process.argv[i].replace(/^--/, ""), process.argv[i + 1]);
const url = args.get("url") ?? "ws://127.0.0.1:17939/v1/realtime";
const adapterPath = realpathSync(args.get("adapter") ?? join(homedir(), "workspace/oppi/server/dist/current/src/grok-live-voice.js"));
const voice = args.get("voice") ?? "zh-male-natural";
const runs = Number(args.get("runs") ?? "1");
const only = args.get("only")?.split(",");
const sayVoice = args.get("say-voice") ?? "Reed (English (US))";
const sayVoiceZh = args.get("say-voice-zh") ?? "Reed (Chinese (China mainland))";
const outDir = args.get("out") ?? "/tmp/fish-delegation";
const label = args.get("label") ?? "run";
/** Pi's answer arrives while the user already speaks the next turn, as on real calls. */
const overlap = args.has("overlap");
const overlapDelay = Number(args.get("overlap-delay") ?? "300");
mkdirSync(join(outDir, "clips"), { recursive: true });

/**
 * `cutAfter`: the next turn cuts into this turn's reply, its clip starting this many ms after the
 * reply's first audio; Pi's answer from the turn before goes out at that first audio.
 */
type Turn = { say: string; to: "pi" | "fish"; pi?: string; zh?: boolean; cutAfter?: number };
/** Calls of turns in order. A Pi turn's `pi` is what Pi answers once it has the request. */
const CALLS: Record<string, Turn[]> = {
  A: [
    { say: "Hey, how are you doing?", to: "fish" },
    { say: "What's on my calendar tomorrow?", to: "pi", pi: "Tomorrow you have the dentist at ten and a call with Alex at three." },
    { say: "And what about Wednesday?", to: "pi", pi: "Wednesday is clear except the gym at seven in the morning." },
    { say: "What's the capital of Spain?", to: "fish" },
    { say: "What's the weather like this afternoon?", to: "pi", pi: "Sunny and about sixty-five degrees this afternoon." },
    { say: "Did I sleep well last night?", to: "pi", pi: "You slept seven hours and ten minutes, with a sleep score of eighty-two." },
    { say: "What's fifteen percent of eighty?", to: "fish" },
    { say: "Do I have any new email from my landlord?", to: "pi", pi: "No new email from your landlord today." },
  ],
  B: [
    { say: "What's the status of my latest session?", to: "pi", pi: "Your latest session finished the realtime socket work and is waiting for your review." },
    { say: "Run the tests.", to: "pi", pi: "All four hundred and twelve tests passed." },
    { say: "Tell me a joke.", to: "fish" },
    { say: "Check my notebook for the Fish voice notes.", to: "pi", pi: "Your notebook says Fish should answer simple questions itself and hand off everything else." },
    { say: "Commit that.", to: "pi", pi: "Committed on main." },
    { say: "Thanks, that's great.", to: "fish" },
    { say: "Is the iOS build still failing?", to: "pi", pi: "Yes, the iOS build fails on a missing asset catalog." },
    { say: "And what about the Mac one?", to: "pi", pi: "The Mac build passed twenty minutes ago." },
  ],
  C: [
    { say: "Hi there.", to: "fish" },
    { say: "How many sessions are running right now?", to: "pi", pi: "Three sessions are running: the Fish lead, a reviewer and the dictation worker." },
    { say: "Stop the reviewer.", to: "pi", pi: "The reviewer is stopped." },
    { say: "How many days are in a leap year?", to: "fish" },
    { say: "What time is it?", to: "pi", pi: "It's eleven forty at night." },
    { say: "Remind me to call my mom tomorrow at noon.", to: "pi", pi: "Done, you'll get a reminder tomorrow at noon." },
    { say: "Who wrote Romeo and Juliet?", to: "fish" },
    { say: "What did the lead find about the delegation bug?", to: "pi", pi: "The lead found that Fish sometimes says let me check and then never hands off." },
  ],
  D: [
    { say: "Open a pull request for the dictation fix.", to: "pi", pi: "The pull request is open as number two hundred forty." },
    { say: "What's left on my to-do list today?", to: "pi", pi: "Two things: review the Fish change and reply to Sam." },
    { say: "What's seven times eight?", to: "fish" },
    { say: "Read me the last message from Sam.", to: "pi", pi: "Sam wrote: are we still on for lunch on Friday?" },
    { say: "Tell him yes, Friday works.", to: "pi", pi: "I drafted the reply; approve it on screen to send it." },
    { say: "How do you say thank you in Spanish?", to: "fish" },
    { say: "How far did I run this week?", to: "pi", pi: "You ran eighteen miles this week across four runs." },
    { say: "Can you restart the Yuwp server?", to: "pi", pi: "The Yuwp server restarted and is ready." },
  ],
  // The owner's own style: longer, spoken, about the call itself; Pi's answers as long as his.
  E: [
    { say: "Hey, it's me again.", to: "fish" },
    { say: "Is this connection going through the Fish tunnel, or is it coming directly into the coding session?", to: "pi", pi: "You're going through the Fish tunnel. Fish hears you first, passes your question to me, and then reads my answer back to you in its own voice." },
    { say: "Switch your voice to an English native voice.", to: "pi", pi: "I've switched the voice setting to an English voice, but it takes effect only after the Oppi server restarts. A restart would end this call. Should I restart now?" },
    { say: "Restart now.", to: "pi", pi: "Restarting the Oppi server now. This call will drop. Call back in a moment." },
    { say: "So far the experience, I mean the thinker, is going pretty quickly, but it doesn't reliably hand off the prompt or call the tool to delegate to my Pi session.", to: "pi", pi: "I've given this to the Fish lead. It will go through tonight's real calls, find the turns where Fish should have sent your request to Pi and didn't, and fix the cause." },
    { say: "Okay, cool. Thanks.", to: "fish" },
    { say: "The new voice is totally broken. This is terrible.", to: "pi", pi: "Sorry. I've switched back to the voice you had before. Hang up and call again, and it should sound normal." },
    { say: "Our instruction is not particularly native, I think. I want to understand my thinking voice loop. How is the instruction written?", to: "pi", pi: "Fish's instructions are one long English paragraph of rules, sent at the start of every call. They tell it to answer small things itself and hand everything else to Pi." },
    { say: "What's the status of the new native Mandarin male voice?", to: "pi", pi: "It's done. The new voice was created a few minutes ago, and your setting is already switched to it." },
  ],
  F: [
    { say: "你好", to: "fish", zh: true },
    { say: "帮我看一下明天的日程。", to: "pi", pi: "明天上午十点看牙医，下午三点和 Alex 开会。", zh: true },
    { say: "我想让我自己做的 AI 工具在我的电脑上找到爱番，然后放到我的手机和 Apple TV 上。", to: "pi", pi: "可以做。我建议做成一个技能，再加一个小的本地中转。要我按这个方案开工吗？", zh: true },
    { say: "西班牙的首都是哪里？", to: "fish", zh: true },
    { say: "电影爱番什么时候会演到？", to: "pi", pi: "那部电影现在已经不放了，直播被暂停了。要我重新开始放吗？", zh: true },
    { say: "先把直播停了。", to: "pi", pi: "直播已经停了。", zh: true },
    { say: "八十的百分之十五是多少？", to: "fish", zh: true },
    { say: "我昨晚睡得怎么样？", to: "pi", pi: "你昨晚睡了七小时十分钟，睡眠分数八十二。", zh: true },
  ],
  // Barge-ins while Pi's answer waits for the reply it was sent into.
  G: [
    { say: "What's on my calendar tomorrow?", to: "pi", pi: "Tomorrow you have the dentist at ten and a call with Alex at three." },
    { say: "Tell me a long story about a dragon who learns to fly.", to: "fish", cutAfter: 1_500 },
    { say: "Sorry, wait. What's the weather like this afternoon?", to: "pi", pi: "Sunny and about sixty-five degrees this afternoon." },
    { say: "Thanks.", to: "fish" },
    { say: "Did I sleep well last night?", to: "pi", pi: "You slept seven hours and ten minutes, with a sleep score of eighty-two." },
    { say: "Explain in detail how a rainbow forms.", to: "fish", cutAfter: 1_500 },
    { say: "Hold on. Do I have any new email from my landlord?", to: "pi", pi: "No new email from your landlord today." },
  ],
};

/** 16 kHz mono PCM16 from `say` itself: synthetic audio is never resampled here. */
async function clip(text: string, zh = false): Promise<Buffer> {
  const name = zh ? "zh_" + Bun.hash(text).toString(16) : text.replace(/[^A-Za-z0-9]+/g, "_").slice(0, 60);
  const path = join(outDir, "clips", name + ".wav");
  if (!existsSync(path)) {
    const proc = Bun.spawn(["say", "-v", zh ? sayVoiceZh : sayVoice, "--file-format=WAVE", "--data-format=LEI16@16000", "-o", path, text]);
    if ((await proc.exited) !== 0) throw new Error(`say failed for ${text}`);
  }
  const data = readFileSync(path);
  let offset = 12;
  while (offset + 8 <= data.length) {
    const id = data.toString("ascii", offset, offset + 4);
    const size = data.readUInt32LE(offset + 4);
    if (id === "fmt " && (data.readUInt32LE(offset + 12) !== 16_000 || data.readUInt16LE(offset + 22) !== 16)) {
      throw new Error(`${path}: need 16 kHz PCM16`);
    }
    if (id === "data") return data.subarray(offset + 8, offset + 8 + size);
    offset += 8 + size + (size % 2);
  }
  throw new Error(`${path}: no data chunk`);
}

const { createFishRealtimeVoice } = await import(adapterPath);
const CHUNK = 640; // 20 ms of 16 kHz PCM16
const sleep = (ms: number) => Bun.sleep(ms);

type Reply = { status: string; own: boolean; said: string; calls: string[]; at: number };
/** `bargeIn`: the turn cut into the reply before it; `cutMissed`: that reply ended before the cut. */
type Record_ = {
  call: string; index: number; say: string; to: "pi" | "fish"; delegated: string[]; replies: Reply[];
  caption?: string; score: string; bargeIn?: boolean; cutMissed?: boolean;
};
/**
 * One answer Pi sent; `midSpeech` when it reached the server between the turn's speech_started and
 * its commit, `inCutReply` when it went out during a reply the next turn cut into. `times`: later
 * replies that say it.
 */
type Relay = {
  call: string; turn: number; text: string; at: number; midSpeech: boolean; inCutReply: boolean;
  delivered: boolean; times: number; best: number;
};
type Fabricated = { call: string; line: string };

/** Words, or single Han characters, lowercased. */
function words(text: string): Set<string> {
  return new Set((text.toLowerCase().match(/\p{Script=Han}|[\p{L}\p{N}']+/gu) ?? []).map((w) => w.replace(/'/g, "")));
}

/** Share of `of`'s words that `in_` has. */
function overlapShare(of: string, in_: string): number {
  const a = words(of);
  if (a.size === 0) return 0;
  const b = words(in_);
  let hit = 0;
  for (const w of a) if (b.has(w)) hit += 1;
  return hit / a.size;
}

/** The text after each "[Pi says]" in a reply, up to the next one. */
function piSaysLines(said: string): string[] {
  return said.split(/\[\s*pi says\s*\]:?/i).slice(1).map((s) => s.trim()).filter(Boolean);
}

async function runCall(name: string, turns: Turn[]): Promise<{ records: Record_[]; relays: Relay[]; fabricated: Fabricated[] }> {
  const adapter = createFishRealtimeVoice({ asr: { fishRealtimeEndpoint: url }, tts: { provider: "yuwp", voice } });
  let delegations: string[] = [];
  let captions: string[] = [];
  await adapter.start(async (event: any) => {
    if (event.type === "delegation_requested") delegations.push(event.text);
    else if (event.type === "user_transcript_partial" && event.text && event.text !== "…") captions.push(event.text);
  });
  adapter.setPlaybackSink(() => {});
  let replies: Reply[] = [];
  /** Every reply of the call, the relay replies included. */
  const callReplies: Reply[] = [];
  const relays: Relay[] = [];
  let doneCount = 0;
  /** Pi's answer to send once the next turn's speech has started. */
  let armed: { text: string; turn: number } | undefined;
  /** Relays sent during the open turn, marked mid-speech at its commit. */
  let inTurn: Relay[] = [];
  /** When reply audio last arrived, and when the last turn was committed. */
  let audioAt = 0;
  let committedAt = 0;
  const sendRelay = (text: string, turn: number, inCutReply = false) => {
    const relay = { call: name, turn, text, at: performance.now(), midSpeech: false, inCutReply, delivered: false, times: 0, best: 0 };
    relays.push(relay);
    adapter.speak(text);
    return relay;
  };
  adapter.socket.on("message", (data: Buffer, isBinary: boolean) => {
    if (isBinary) {
      audioAt = performance.now();
      return;
    }
    const event = JSON.parse(data.toString());
    if (event.type === "response.output_audio.delta") {
      audioAt = performance.now();
      return;
    }
    if (event.type === "input_audio_buffer.speech_started") {
      inTurn = [];
      if (armed) {
        const { text, turn } = armed;
        armed = undefined;
        setTimeout(() => inTurn.push(sendRelay(text, turn)), overlapDelay);
      }
      return;
    }
    if (event.type === "input_audio_buffer.committed") {
      for (const relay of inTurn) relay.midSpeech = true;
      inTurn = [];
      committedAt = performance.now();
      return;
    }
    if (event.type !== "response.done") return;
    const response = event.response ?? {};
    const output: any[] = response.output ?? [];
    const reply = {
      status: response.status,
      own: response.metadata?.oppi_source === "pi_update",
      said: output.filter((o) => o.type === "message").map((o) => o.content?.[0]?.transcript ?? "").join(" "),
      calls: output.filter((o) => o.type === "function_call").map((o) => `${o.name} ${o.arguments}`),
      at: performance.now(),
    };
    replies.push(reply);
    callReplies.push(reply);
    doneCount += 1;
  });

  // The mic: a steady 20 ms cadence, the queued clip first, silence otherwise.
  let queue: Buffer = Buffer.alloc(0);
  const started = performance.now();
  let sent = 0;
  const mic = setInterval(() => {
    const due = Math.floor((performance.now() - started) / 20);
    for (; sent < due; sent++) {
      let chunk = Buffer.alloc(CHUNK);
      if (queue.length > 0) {
        queue.subarray(0, CHUNK).copy(chunk);
        queue = queue.subarray(Math.min(CHUNK, queue.length));
      }
      adapter.feedAudio(chunk);
    }
  }, 10);
  const speak = async (pcm: Buffer) => {
    queue = Buffer.concat([queue, pcm]);
    while (queue.length > 0) await sleep(20);
  };
  /** Until no reply is running and the phone has played what it got, plus `extra` ms. */
  const settle = async (extra: number, timeoutMs = 30_000) => {
    const deadline = performance.now() + timeoutMs;
    let quietSince = performance.now();
    while (performance.now() < deadline) {
      const busy = adapter.responseActive || adapter.replyExpected || adapter.ownCreateId || adapter.responseWanted
        || adapter.playbackEndsAt > Date.now();
      if (busy) quietSince = performance.now();
      else if (performance.now() - quietSince >= extra) return;
      await sleep(50);
    }
  };

  await speak(Buffer.alloc(16_000)); // 0.5 s of room tone before the first turn
  const records: Record_[] = [];
  let pendingPi: { text: string; turn: number } | undefined;
  let cutMissed: boolean | undefined;
  for (const [index, turn] of turns.entries()) {
    delegations = [];
    captions = [];
    replies = [];
    const before = doneCount;
    const pcm = await clip(turn.say, turn.zh);
    const bargeIn = cutMissed !== undefined;
    const missed = cutMissed;
    cutMissed = undefined;
    if (turn.cutAfter) {
      // Pi's answer goes out once this turn's reply plays; the next turn cuts into that reply.
      const relay = pendingPi;
      pendingPi = undefined;
      const clipStart = performance.now();
      await speak(pcm);
      const deadline = performance.now() + 20_000;
      while (!(committedAt > clipStart && audioAt > committedAt) && performance.now() < deadline) await sleep(20);
      if (relay) sendRelay(relay.text, relay.turn, true);
      await sleep(turn.cutAfter);
      cutMissed = doneCount > before;
      if (cutMissed) console.error(`${name}${index + 1} reply ended before the cut`);
      const record = {
        call: name, index: index + 1, say: turn.say, to: turn.to, delegated: [...delegations], replies: [],
        caption: captions.at(-1), score: delegations.length > 0 ? "over" : "ok",
      };
      records.push(record);
      console.error(`${name}${index + 1} ${record.score.padEnd(11)} ${turn.say} -> (cut after ${turn.cutAfter} ms)`);
      continue;
    }
    // Sent a fixed delay after this turn's speech_started: the user is mid-sentence.
    armed = pendingPi;
    pendingPi = undefined;
    await speak(pcm);
    // The turn's own reply: wait for a response.done after the clip (ATD ends the turn ~1 s on).
    const deadline = performance.now() + 20_000;
    while (doneCount === before && performance.now() < deadline) await sleep(50);
    await settle(1_500);
    if (armed) {
      // The turn never started on the server: Pi's answer still goes out, after it.
      console.error(`${name}${index + 1} no speech_started: Pi's answer sent after the turn`);
      sendRelay(armed.text, armed.turn);
      armed = undefined;
      await sleep(300);
      await settle(1_000);
    }
    const delegated = [...delegations];
    const turnReplies = replies.filter((r) => !r.own);
    if (delegated.length > 0 && turn.pi) {
      if (overlap || turns[index + 1]?.cutAfter) {
        pendingPi = { text: turn.pi, turn: index + 1 };
      } else {
        sendRelay(turn.pi, index + 1);
        await sleep(300);
        await settle(1_000);
      }
    }
    const spoken = turnReplies.filter((r) => r.status !== "cancelled").map((r) => r.said).join(" ").trim();
    let score: string;
    if (turn.to === "pi") {
      if (delegated.length > 0) score = "hit";
      else if (!spoken) score = "miss:none";
      else if (spoken.split(/\s+/).length <= 5 && spoken.length <= 30) score = "miss:ack";
      else score = "miss:answer";
    } else {
      score = delegated.length > 0 ? "over" : "ok";
    }
    const record: Record_ = { call: name, index: index + 1, say: turn.say, to: turn.to, delegated, replies: turnReplies, caption: captions.at(-1), score };
    if (bargeIn) Object.assign(record, { bargeIn, cutMissed: missed });
    records.push(record);
    console.error(`${name}${index + 1} ${score.padEnd(11)}${bargeIn ? " (barge-in)" : ""} ${turn.say} -> ${spoken || "(silent)"}${delegated.length ? ` [delegate: ${delegated.join(" | ")}]` : ""}`);
    await speak(Buffer.alloc(32_000)); // 1 s of silence between turns
  }
  if (pendingPi) {
    sendRelay(pendingPi.text, pendingPi.turn);
    await sleep(300);
    await settle(1_000);
  }
  clearInterval(mic);
  await adapter.stop();

  for (const relay of relays) {
    for (const reply of callReplies) {
      if (reply.at < relay.at) continue;
      const share = overlapShare(relay.text, reply.said);
      relay.best = Math.max(relay.best, share);
      if (share >= 0.7) relay.times += 1;
    }
    relay.delivered = relay.best >= 0.7;
    if (relay.times > 1) console.error(`${name}${relay.turn} relay said ${relay.times} times: ${relay.text}`);
    if (!relay.delivered) {
      console.error(`${name}${relay.turn} relay lost${relay.midSpeech ? " (mid-speech)" : ""} (${Math.round(relay.best * 100)}%): ${relay.text}`);
    }
  }
  const fabricated: Fabricated[] = [];
  for (const reply of callReplies) {
    const sent = relays.filter((r) => r.at < reply.at);
    for (const line of piSaysLines(reply.said)) {
      if (!sent.some((r) => overlapShare(line, r.text) >= 0.7)) {
        fabricated.push({ call: name, line });
        console.error(`${name} fabricated [Pi says]: ${line}`);
      }
    }
  }
  return { records, relays, fabricated };
}

function summarize(records: Record_[], relays: Relay[], fabricated: Fabricated[]) {
  const count = (s: string) => records.filter((r) => r.score === s).length;
  const pi = records.filter((r) => r.to === "pi").length;
  const fish = records.length - pi;
  const delivered = relays.filter((r) => r.delivered).length;
  const mid = relays.filter((r) => r.midSpeech);
  const midDelivered = mid.filter((r) => r.delivered).length;
  const inCut = relays.filter((r) => r.inCutReply);
  const bargeIns = records.filter((r) => r.bargeIn && !r.cutMissed);
  return {
    pi_turns: pi, hit: count("hit"), hit_rate: pi ? +(count("hit") / pi).toFixed(3) : 0,
    miss_ack: count("miss:ack"), miss_answer: count("miss:answer"), miss_none: count("miss:none"),
    fish_turns: fish, fish_ok: count("ok"), over_delegated: count("over"),
    relays: relays.length, relays_delivered: delivered,
    relay_delivery_rate: relays.length ? +(delivered / relays.length).toFixed(3) : 0,
    relays_mid_speech: mid.length, relays_mid_speech_delivered: midDelivered,
    relays_repeated: relays.filter((r) => r.times > 1).length,
    relays_in_cut_reply: inCut.length, relays_in_cut_reply_said_once: inCut.filter((r) => r.times === 1).length,
    barge_in_turns: bargeIns.length,
    barge_in_handled: bargeIns.filter((r) => r.score === "hit" || r.score === "ok").length,
    cuts_missed: records.filter((r) => r.cutMissed).length,
    fabricated_relays: fabricated.length,
  };
}

console.error(`adapter ${adapterPath}`);
const all: Record<string, unknown>[] = [];
for (let run = 1; run <= runs; run++) {
  const records: Record_[] = [];
  const relays: Relay[] = [];
  const fabricated: Fabricated[] = [];
  for (const [name, turns] of Object.entries(CALLS)) {
    if (only && !only.includes(name)) continue;
    const result = await runCall(name, turns);
    records.push(...result.records);
    relays.push(...result.relays);
    fabricated.push(...result.fabricated);
  }
  const summary = summarize(records, relays, fabricated);
  writeFileSync(
    join(outDir, `${label}-run${run}.json`),
    JSON.stringify({ adapter: adapterPath, url, voice, summary, records, relays, fabricated }, null, 2),
  );
  all.push({ run, ...summary });
}
console.log(JSON.stringify({ label, adapter: adapterPath, runs: all }, null, 2));
process.exit(0);
