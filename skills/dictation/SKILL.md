---
name: dictation
description: "Add, remove or list Yuwp dictation dictionary phrases (vocabulary hints for names and terms) with `yuwp-asr dict`. Not transcribing files (transcribe) or speech output (tts)."
container: false
---

# Dictation dictionary

Yuwp sends its dictionary to the speech model with every dictation and every API stream: phrases the model should expect (names, product terms, jargon). They are recognition hints, not find-and-replace rules. Edit the dictionary only through `yuwp-asr dict`; there is no GUI editor, and Settings only shows the list.

## Binary

```bash
YUWP_ASR=/Applications/Yuwp.app/Contents/MacOS/yuwp-asr
# repo build: ~/workspace/yuwp/.build/out/Products/Release/yuwp-asr (needs the `dict` command, Yuwp 0.4.0+)
```

## Commands

Always pass `--json` and read the result; it is one object on stdout.

```bash
"$YUWP_ASR" dict add "Fable" "clanker farm" --json
"$YUWP_ASR" dict remove "clanker farm" --json
"$YUWP_ASR" dict list --json
"$YUWP_ASR" dict path
```

Result shape (every command but `path`), one line with sorted keys:

```json
{"added":[],"path":"/Users/me/Library/Application Support/Yuwp/dictionary.json","phrases":["Fable","clanker farm"],"removed":[],"unchanged":["fable"]}
```

Errors: `{"error":{"code":"invalid_phrase","message":"..."}}` and a nonzero exit.

- Idempotent: adding a phrase already present in any case, or removing a missing one, exits 0 and lists it under `unchanged`. The first spelling stays; to change case, remove then add.
- Phrases are trimmed. A phrase that starts with `-` goes after `--`: `dict add --json -- "-ish"`.
- Limits: 100 phrases, 256 UTF-8 bytes each, 8192 bytes total; no empty phrases or control characters. An add is all or nothing.

| Exit | Meaning | `error.code` |
|---|---|---|
| 0 | done, or nothing to change | |
| 1 | file unreadable or unwritable; a corrupt file is left untouched | `file_error` |
| 2 | usage error or invalid phrase | `usage`, `invalid_phrase` |
| 3 | the add would pass a limit; remove phrases first | `limit_exceeded` |

## What the model receives

The server merges, in order: the client's own `contextual_strings`, Yuwp's dictionary, then the global list in Oppi's saved dictation dictionary (`~/.config/oppi/settings/dictation-dictionary.json`). It drops case-insensitive repeats and trims to the same limits, so Yuwp's phrases win over Oppi's. A running `yuwp-asr serve` re-reads the files when they change: the next dictation uses the edit, no restart.

Edit Oppi's list in Oppi, not here. Keep the dictionary to terms the model gets wrong; every phrase lengthens the prompt of every dictation.

## Testing without touching the real file

`YUWP_DICTIONARY_PATH=/tmp/dict.json` points both `dict` and `serve` at another file; `OPPI_DATA_DIR` does the same for Oppi's. Use them in tests and demos so the owner's dictionary stays as it is.
