"""Owner listening check for the consensus references: one static HTML page per
language (seeded sample of kept boundaries, audio embedded) plus Praat TextGrids
of the sampled clips. Output stays in the ignored data directory.
"""

from __future__ import annotations

import base64
import html
import io
import json
import random
import shutil
import wave
from pathlib import Path
from typing import Any

WINDOW_SECONDS = 0.6


def _read_wav(path: Path) -> tuple[bytes, int]:
    with wave.open(str(path)) as reader:
        return reader.readframes(reader.getnframes()), reader.getframerate()


def _snippet(frames: bytes, rate: int, center: float) -> tuple[str, float]:
    """Base64 WAV of center ± WINDOW_SECONDS (clipped to the clip) and the boundary offset inside it."""
    start = max(0, int((center - WINDOW_SECONDS) * rate))
    end = min(len(frames) // 2, int((center + WINDOW_SECONDS) * rate))
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as writer:
        writer.setnchannels(1)
        writer.setsampwidth(2)
        writer.setframerate(rate)
        writer.writeframes(frames[start * 2:end * 2])
    return base64.b64encode(buffer.getvalue()).decode(), center - start / rate


def _context(units: list[dict[str, Any]], index: int, kind: str, joiner: str) -> tuple[str, str]:
    cut = index if kind == "start" else index + 1
    left = joiner.join(u["text"] for u in units[max(0, cut - 3):cut])
    right = joiner.join(u["text"] for u in units[cut:cut + 3])
    return left, right


def _textgrid(path: Path, duration: float, tiers: dict[str, list[tuple[float, str]]]) -> None:
    lines = ['File type = "ooTextFile"', 'Object class = "TextGrid"', "", "xmin = 0", f"xmax = {duration}",
             "tiers? <exists>", f"size = {len(tiers)}", "item []:"]
    for number, (name, points) in enumerate(tiers.items(), 1):
        unique: list[tuple[float, str]] = []
        for time, mark in sorted(points):
            if not unique or time > unique[-1][0]:
                unique.append((time, mark))
        lines += [f"    item [{number}]:", '        class = "TextTier"', f'        name = "{name}"',
                  "        xmin = 0", f"        xmax = {duration}", f"        points: size = {len(unique)}"]
        for index, (time, mark) in enumerate(unique, 1):
            escaped = mark.replace('"', '""')
            lines += [f"        points [{index}]:", f"            number = {time}", f'            mark = "{escaped}"']
    path.write_text("\n".join(lines) + "\n")


def write_spotcheck(root: Path, language: str, set_names: list[str], count: int, seed: str, out: Path) -> Path:
    from .timing import VOTERS, set_dir
    from .timing_sources import read_clips

    candidates: list[tuple[str, dict[str, Any], int, str, bool]] = []
    clip_info: dict[tuple[str, str], tuple[dict[str, Any], dict[str, Any], dict[str, Any]]] = {}
    for name in set_names:
        directory = set_dir(root, name)
        reference = json.loads((directory / "reference.json").read_text())
        records = {r["clip"]: r for r in read_clips(directory)}
        votes = {v: json.loads((directory / "votes" / f"{v}.json").read_text())["clips"] for v in VOTERS}
        for clip in reference["clips"]:
            clip_info[(name, clip["clip"])] = (clip, records[clip["clip"]], votes)
            token_starts = {t["units"][0] for t in clip["tokens"]}
            token_ends = {t["units"][1] - 1 for t in clip["tokens"]}
            for index, unit in enumerate(clip["units"]):
                for kind, edges in (("start", token_starts), ("end", token_ends)):
                    if unit[kind] is not None:
                        candidates.append((name, clip, index, kind, index in edges))
    rng = random.Random(f"{seed}-spotcheck-{language}")
    if language == "ja":
        # Half the sample from mora boundaries inside tokens: the ones no Japanese human label backs.
        inner = [c for c in candidates if not c[4]]
        edge = [c for c in candidates if c[4]]
        take_inner = min(len(inner), count // 2)
        sample = rng.sample(inner, take_inner) + rng.sample(edge, min(len(edge), count - take_inner))
    else:
        sample = rng.sample(candidates, min(count, len(candidates)))
    sample.sort(key=lambda c: (c[0], c[1]["clip"], c[2], c[3]))

    page_dir = out / language
    shutil.rmtree(page_dir, ignore_errors=True)
    (page_dir / "textgrids").mkdir(parents=True)
    joiner = " " if language == "en" else ""
    entries = []
    audio_cache: dict[str, tuple[bytes, int]] = {}
    for number, (name, clip, index, kind, token_edge) in enumerate(sample, 1):
        _, record, votes = clip_info[(name, clip["clip"])]
        if record["audio"] not in audio_cache:
            audio_cache[record["audio"]] = _read_wav(Path(record["audio"]))
        frames, rate = audio_cache[record["audio"]]
        time = clip["units"][index][kind]
        audio, offset = _snippet(frames, rate, time)
        left, right = _context(clip["units"], index, kind, joiner)
        slot = 0 if kind == "start" else 1
        entries.append({
            "id": f"{name}/{clip['clip']}/{index}/{kind}", "set": name, "clip": clip["clip"], "unit": index,
            "kind": kind, "time": time, "offset": offset, "left": left, "right": right,
            "token_edge": token_edge, "audio": audio,
            "votes": {v: (None if votes[v][clip["clip"]][index][slot] is None
                          else votes[v][clip["clip"]][index][slot] - time + offset) for v in VOTERS},
        })
    for name, clip_id in sorted({(e["set"], e["clip"]) for e in entries}):
        clip, record, votes = clip_info[(name, clip_id)]
        tiers: dict[str, list[tuple[float, str]]] = {"reference-start": [], "reference-end": []}
        for voter in VOTERS:
            tiers[f"{voter}-start"], tiers[f"{voter}-end"] = [], []
        for index, unit in enumerate(clip["units"]):
            for slot, kind in enumerate(("start", "end")):
                if unit[kind] is not None:
                    tiers[f"reference-{kind}"].append((unit[kind], unit["text"]))
                for voter in VOTERS:
                    value = votes[voter][clip_id][index][slot]
                    if value is not None:
                        tiers[f"{voter}-{kind}"].append((value, unit["text"]))
        stem = f"{name}-{clip_id}"
        _textgrid(page_dir / "textgrids" / f"{stem}.TextGrid", record["duration"], tiers)
        shutil.copyfile(record["audio"], page_dir / "textgrids" / f"{stem}.wav")
    page = page_dir / "index.html"
    page.write_text(PAGE.replace("__LANG__", language).replace("__TITLE__", html.escape(
        f"Word-timing spot check ({language}): {len(entries)} boundaries from {', '.join(set_names)}"))
        .replace("__DATA__", json.dumps(entries, ensure_ascii=False)))
    return page


PAGE = """<!doctype html>
<html lang="__LANG__"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>__TITLE__</title>
<style>
body{font:15px -apple-system,system-ui,sans-serif;margin:16px;max-width:900px}
.entry{border:1px solid #ccc;border-radius:8px;padding:10px;margin:10px 0}
.entry.ok{border-color:#2a2;background:#f3fff3}.entry.off{border-color:#c22;background:#fff3f3}
.entry.text{border-color:#c80;background:#fffaf0}
.ctx{font-size:20px;margin:4px 0}.ctx b{color:#c22}
canvas{width:100%;height:80px;background:#fafafa;display:block;margin:6px 0}
button{font-size:14px;margin:2px 4px 2px 0;padding:4px 8px}.meta{color:#666;font-size:12px}
#summary{position:sticky;top:0;background:#fff;padding:6px 0;border-bottom:1px solid #ddd}
</style></head><body>
<h2>__TITLE__</h2>
<p>Each card is one boundary from the consensus reference (red line). Listen to <i>before</i> and <i>after</i>:
the left text should end and the right text begin at the line. Mark <b>OK</b>, <b>off &gt; 50 ms</b>, or
<b>wrong text</b>. Grey ticks are the individual aligners as they voted (CTC ticks before their offset correction). Results stay in this browser; use Export to save them.
Gate: the set fails if more than 5% of judged boundaries are off by more than 50 ms.</p>
<div id="summary"></div><div id="list"></div>
<script>
const DATA = __DATA__;
const KEY = "yuwp-word-timing-spotcheck-__LANG__";
const verdicts = JSON.parse(localStorage.getItem(KEY) || "{}");
const ctx = new (window.AudioContext || window.webkitAudioContext)();
function decode(b64){const bin=atob(b64);const view=new DataView(new ArrayBuffer(bin.length));
  for(let i=0;i<bin.length;i++)view.setUint8(i,bin.charCodeAt(i));
  const rate=view.getUint32(24,true);const n=(bin.length-44)/2;const pcm=new Float32Array(n);
  for(let i=0;i<n;i++)pcm[i]=view.getInt16(44+2*i,true)/32768;return {pcm,rate};}
function play(e,from,to){const {pcm,rate}=e.decoded;const a=Math.max(0,Math.floor(from*rate));
  const b=Math.min(pcm.length,Math.floor(to*rate));if(b<=a)return;const buf=ctx.createBuffer(1,b-a,rate);
  buf.copyToChannel(pcm.subarray(a,b),0);const src=ctx.createBufferSource();src.buffer=buf;
  src.connect(ctx.destination);ctx.resume();src.start();}
function draw(canvas,e){const {pcm,rate}=e.decoded;const w=canvas.width=canvas.clientWidth*2;const h=canvas.height=160;
  const g=canvas.getContext("2d");g.fillStyle="#888";const step=pcm.length/w;
  let peak=1e-3;for(const v of pcm)peak=Math.max(peak,Math.abs(v));const s=0.95/peak;
  for(let x=0;x<w;x++){let lo=1,hi=-1;for(let i=Math.floor(x*step);i<Math.floor((x+1)*step);i++){
    lo=Math.min(lo,pcm[i]);hi=Math.max(hi,pcm[i]);}g.fillRect(x,h/2-hi*s*h/2,1,Math.max(1,(hi-lo)*s*h/2));}
  const dur=pcm.length/rate;g.fillStyle="#999";
  for(const [k,v] of Object.entries(e.votes)){if(v===null)continue;g.fillRect(v/dur*w-1,0,2,24);}
  g.fillStyle="#d00";g.fillRect(e.offset/dur*w-1,0,3,h);
  g.fillStyle="#000";g.font="20px sans-serif";g.fillText("±50 ms",e.offset/dur*w+6,h-6);
  g.fillStyle="rgba(200,0,0,.12)";g.fillRect((e.offset-.05)/dur*w,0,.1/dur*w,h);}
function summary(){const judged=DATA.filter(e=>verdicts[e.id]);const off=judged.filter(e=>verdicts[e.id]==="off").length;
  const text=judged.filter(e=>verdicts[e.id]==="text").length;const rate=judged.length?off/judged.length:0;
  document.getElementById("summary").innerHTML=`Judged ${judged.length}/${DATA.length} · off &gt;50 ms ${off} (${(rate*100).toFixed(1)}%) · wrong text ${text} · `+
  (judged.length===DATA.length?(rate>0.05?"<b style=color:#c22>FAIL</b>":"<b style=color:#2a2>PASS</b>"):"gate pending")+
  ` <button onclick="exportJSON()">Export JSON</button>`;}
function exportJSON(){const rows=DATA.map(e=>({id:e.id,set:e.set,clip:e.clip,unit:e.unit,kind:e.kind,time:e.time,
  left:e.left,right:e.right,verdict:verdicts[e.id]||null}));const blob=new Blob([JSON.stringify(rows,null,1)],{type:"application/json"});
  const a=document.createElement("a");a.href=URL.createObjectURL(blob);a.download="spotcheck-__LANG__.json";a.click();}
const list=document.getElementById("list");
DATA.forEach((e,i)=>{e.decoded=decode(e.audio);const div=document.createElement("div");div.className="entry "+(verdicts[e.id]||"");
  div.innerHTML=`<div class=meta>#${i+1} · ${e.set} · ${e.clip} · unit ${e.unit} ${e.kind}${e.token_edge?" · token edge":" · inside token"} · ${e.time.toFixed(3)} s</div>
  <div class=ctx>${e.left}<b>│</b>${e.right}</div><canvas></canvas>
  <button data-p="b">▶ before</button><button data-p="a">after ▶</button><button data-p="w">▶ ±150 ms</button><button data-p="all">▶ whole snippet</button>
  &nbsp; <button data-v="ok">OK</button><button data-v="off">off &gt; 50 ms</button><button data-v="text">wrong text</button>`;
  list.appendChild(div);draw(div.querySelector("canvas"),e);
  div.querySelectorAll("button[data-p]").forEach(b=>b.onclick=()=>{const p=b.dataset.p;
    if(p==="b")play(e,e.offset-.4,e.offset);if(p==="a")play(e,e.offset,e.offset+.4);
    if(p==="w")play(e,e.offset-.15,e.offset+.15);if(p==="all")play(e,0,99);});
  div.querySelectorAll("button[data-v]").forEach(b=>b.onclick=()=>{verdicts[e.id]=b.dataset.v;
    localStorage.setItem(KEY,JSON.stringify(verdicts));div.className="entry "+b.dataset.v;summary();});});
summary();
</script></body></html>
"""
