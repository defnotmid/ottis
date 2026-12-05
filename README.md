# ottis

<img src="art/logo.png" width="96" alt="Ottis, ottis's mascot: a pixel-art sea otter holding a microphone">

Text to speech with word timings, in Odin. It runs Kyutai's
[Pocket TTS](https://github.com/kyutai-labs/pocket-tts) (100M parameters, CPU)
through ONNX Runtime and writes a WAV plus a Whisper-style JSON of when each
word is spoken, which onimite's `captions{}` reads as is.

```sh
git clone -b v0.1.24 https://github.com/defnotmid/oicut ../oicut   # next to ottis
git clone -b v0.1.26 https://github.com/defnotmid/oplat ../oplat   # next to ottis
mkdir -p build
odin build . -o:speed -collection:deps=.. -out:build/ottis
build/ottis say "The keeper climbed the spiral stairs." -o line.wav -words line.json
build/ottis say -f script.txt -voice marius -seed 3 -o scene.wav -words scene.json
build/ottis say "Hello there." -voice prompt.wav -o cloned.wav
build/ottis clone prompt.wav -o voice.safetensors
build/ottis voices
```

The binary needs nothing installed. On first use it downloads, into
`$OTTIS_DATA` or the user data directory (`-data DIR` to override):

- ONNX Runtime 1.30.0's library for the platform (Linux x64/arm64, macOS
  arm64, Windows x64), from Microsoft's NuGet package
  `Microsoft.ML.OnnxRuntime` (157 MB, every platform's library in one; only
  this platform's is kept),
- the `english_2026-04` ONNX bundle (about 440 MB) and the chosen voice,
- the word aligner, wav2vec2-base-960h as ONNX (378 MB),

each checked against a pinned SHA-256 (`assets/pins.odin`). `ottis fetch`
does this up front; `ottis fetch -verify` re-hashes everything. Downloads use
the system libcurl on Linux and macOS and WinHTTP on Windows.

**Voice cloning**: `-voice` also takes a recording (WAV, FLAC, MP3, Ogg
Vorbis or Opus, M4A, WebM; channels averaged to mono; one speaker, 5 to 30
seconds of clean speech, cut at 30 s, trailing silence trimmed). Its Mimi
encoding primes the model as a built-in voice's prompt does; `ottis clone`
saves that state as a `.safetensors` file that `-voice` loads without
encoding again. Clone only voices you may use: your own, or a speaker who
agreed to it.

**Word timings** come from forced alignment: each chunk's text is aligned
to its generated audio by a CTC speech recognizer (20 ms frames), so cues
land where the word is actually spoken. Words it cannot spell, such as numbers
("$3.50" said as "three fifty"), share the span between their neighbours
and are marked `"estimated": true`.

**Loudness**: every line comes out at -23 LUFS integrated (EBU R128,
measured as the mono file it is; it reads -20 on both channels of a stereo
mix), whatever the voice. The shipped voices speak at -35 to -19 LUFS of
their own; each line is scaled by one gain to the target. Speech peaks 12 to
23 dB over its loudness, so where the gain would put the true peak over
-1 dBTP it stops there, and that line lands under -23 by the difference.
Word timings are taken before the gain and do not change. A louder master is
the mix's: a limiter after the voices, as onimite's master has.

**Determinism**: the only randomness is the flow head's noise, drawn from
ottis's own seeded generator; the same text, voice and `-seed` give the same
samples on a given CPU (`say` prints their SHA-256). Every graph runs on
one thread, so neither the machine's core count nor the lanes a caller runs
changes them.

## As a library

```odin
import "deps:ottis/assets"   // with -collection:deps=.. from a sibling project
import "deps:ottis/pocket"

root, _ := assets.data_dir()
library, err := assets.fetch(root, "alba")           // runtime, bundle, aligner, voice
engine: pocket.Engine
pocket.engine_init(&engine, root, library)            // once per process
voice, _ := pocket.voice_load(&engine, root, "alba")  // named voice, .safetensors, or audio file
// or clone from samples / file and optionally save the state:
// voice, _ := pocket.voice_clone(&engine, samples, sample_rate, "custom")
// voice, _ := pocket.voice_clone_file(&engine, "prompt.wav")
// pocket.voice_save(&engine, &voice, "custom.safetensors")
result: pocket.Result
pocket.synthesize(&engine, &voice, "Hello there.", pocket.DEFAULT_OPTIONS, &result)
// result.audio: mono f32 at result.sample_rate (24 kHz), at -23 LUFS
// result.words: { text, index, start, end, estimated } for every source word
// result.chunks: generated chunks with their spans and word ranges
// a word's or chunk's text is a span of result.text: pocket.text_of(&result, word.text)
// the result owns all of it: the text it was spoken from may go
pocket.result_destroy(&result)                     // frees it where it was made

// several lines, each line's failure in its result's err: lane code
// (oplat's work), called with the same arguments on every lane the caller
// runs; on a thread that is no lane the lines run in order:
jobs := []pocket.Job{{&voice, "Hello there.", pocket.DEFAULT_OPTIONS}, {&voice, "Goodbye.", pocket.DEFAULT_OPTIONS}}
results := make([]pocket.Result, len(jobs))
pocket.synthesize_batch(&engine, jobs, results)
```

ottis starts no threads, and ONNX Runtime runs no graph on threads of its
own: each runs on the thread that calls (the runtime's environment keeps
one idle thread). After `engine_init` the engine is read-only (but for the
encoder, which the first `voice_clone` loads under a lock):
`synthesize` can run on several threads at once with their own `Result`s,
and gives the same samples as when run alone. `synthesize_batch` spreads
whole lines over the caller's lanes, so a batch takes as many cores, and as
much memory (at its peak about 140 MB per line in flight on Linux x64), as
there are lanes. Sessions keep no memory arena, so a line's memory
is freed when it ends (the C allocator may hold it until trimmed). `pocket.VERSION` changes whenever the output for the
same inputs does: a store of synthesized lines keys on it, the pins in
`assets`, the text, the voice and the options.

On macOS, an app signed with the hardened runtime (as notarization
requires) needs the `com.apple.security.cs.disable-library-validation`
entitlement: the ONNX Runtime library ottis downloads is signed by
Microsoft, and library validation only loads libraries signed by the app's
own team.

Layout: `assets/` (pins, download, archive extraction), `ort/` (ONNX
Runtime C API, loaded at run time), `spm/` (SentencePiece Unigram
tokenizer), `pocket/` (chunking, generation, loudness), `align/` (resampling, CTC
forced alignment), `wav/` (audio files to mono, WAV writing), `main.odin`
(CLI). `PLAN.md` holds the plan, including the native port. Audio decoding
and WAV writing are [oicut](https://github.com/defnotmid/oicut) v0.1.24's,
and the batch's lanes are [oplat](https://github.com/defnotmid/oplat)
v0.1.26's: the two dependencies outside the Odin install. Clone them next
to ottis and build with `-collection:deps=..`. ottis builds with Odin `dev-2026-12` or
later (the runtime is extracted with its `core:archive/zip`).
`tools/fetch_third_party.sh` clones the upstream Pocket TTS sources, at the
pinned commit the port follows, into `third_party/` (gitignored, not needed
to build).

ottis is MIT-licensed (`LICENSE`). Licences of what is downloaded, and of
behaviour ported from elsewhere: `THIRD_PARTY_NOTICES.md`. Audio made with
ottis should credit *Pocket TTS by Kyutai (CC-BY-4.0)*.

The mascot, Ottis, is drawn by `tools/mascot` (`odin run tools/mascot
-collection:deps=.. -- art`): `art/logo.svg` keeps its eyes, mouths
(closed, "ah", "oo", "ee") and sound waves as layers a script can switch by
id, so Ottis can lip-sync to ottis's own word cues. Each colour is one
traced path, and a hidden `silhouette` (the whole otter as one outline)
gives onimite's `outline{ svg = "logo.svg", id = "silhouette" }` a shape to
morph, extrude or collide.

`demo/` is a 28 second showcase made with onimite: Ottis says what ottis
does in four voices, and lip-syncs to the word times ottis returns, over a
score by odawg (`onimite render demo/video.lua`; see `demo/README.md`).
