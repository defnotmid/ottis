# Third-party notices

ottis's source is its own. It downloads the following at run time (`ottis
fetch`, or the first `ottis say`), each pinned by SHA-256 in
`assets/pins.odin`; none of it is in this repository or the binary.

| What | From | Licence |
| --- | --- | --- |
| ONNX Runtime 1.30.0 (CPU) | nuget.org package Microsoft.ML.OnnxRuntime 1.30.0 (Microsoft) | MIT; its `LICENSE` and `ThirdPartyNotices.txt` are extracted next to the library |
| Pocket TTS `english_2026-04` weights | Kyutai, huggingface.co/kyutai/pocket-tts | CC-BY-4.0 |
| ONNX export of those weights | huggingface.co/KevinAHM/pocket-tts-onnx | CC-BY-4.0 (fetched as `english_2026-04/LICENSE`) |
| Precomputed voices | huggingface.co/kyutai/pocket-tts-without-voice-cloning | CC-BY-4.0; each voice's source recording carries its own licence, listed at huggingface.co/kyutai/tts-voices (`cosette` comes from Expresso and `jean` from EARS: non-commercial) |
| wav2vec2-base-960h (word aligner) | Facebook AI, exported to ONNX by huggingface.co/onnx-community/wav2vec2-base-960h-ONNX | Apache-2.0 |

Attribution for audio made with ottis: *Pocket TTS by Kyutai (CC-BY-4.0).*

Kyutai's acceptable-use terms for Pocket TTS prohibit, among other things,
voice impersonation or cloning without explicit and lawful consent, and
presenting generated audio as genuine recordings of real people or events.

## Built into ottis

Audio files are decoded and WAVs written by
[oicut](https://github.com/defnotmid/oicut) v0.1.23 (`deps:oicut/audio`,
`deps:oicut/audio/wav`), and the mascot tool's PNGs by its image package;
`synthesize_batch` shares lines out over the caller's lanes, from
[oplat](https://github.com/defnotmid/oplat) v0.1.24 (`deps:oplat/work`). A
program that ships ottis carries these licences:

| Component | In ottis | Licence file |
| --- | --- | --- |
| oicut | audio decoding (WAV, FLAC, MP3, Ogg Vorbis and Opus, MP4/M4A, WebM), WAV writing | `LICENSES/oicut-MIT.txt` |
| libopus | oicut's Opus decoder is a restructured port | `LICENSES/libopus-BSD-3-Clause.txt` |
| Apple ALAC | oicut's ALAC decoder is a restructured port | `LICENSES/alac-Apache-2.0.txt` |
| oplat | the lanes `synthesize_batch` shares lines out over (`work`) | `LICENSES/oplat-MIT.txt` |

Odin's core library is linked in too (zlib licence). Through `core:archive/zip`
it brings ports of zlib-ng's deflate (zlib licence), libbzip2 (bzip2 licence)
and the LZMA SDK's LZMA and PPMd (public domain); none asks for a notice in a
binary.

## Behaviour ported from other projects

- **Pocket TTS** (github.com/kyutai-labs/pocket-tts, MIT, Kyutai): text
  preparation and chunking, the generation loop's end-of-speech rule and
  lengths, and the decoder fade-in (`pocket/text.odin`, `pocket/tts.odin`).
  Its licence, from kyutai-labs/pocket-tts at b94db17:
  `LICENSES/pocket-tts-MIT.txt`.
- **ITU-R BS.1770-4 loudness** (`pocket/loudness.odin`): ported from
  odawg's meter (MIT, the same author), whose K-weighting at rates other
  than 48 kHz uses libebur128's analog prototype constants (MIT).
- **torchaudio's CTC forced alignment** (BSD-2-Clause): the Viterbi
  formulation `align/align.odin` follows (reimplemented).
- **SentencePiece** (github.com/google/sentencepiece, Apache-2.0): the Unigram
  Viterbi encoding `spm/spm.odin` reproduces (reimplemented, not copied).
- **ONNX Runtime's C API** (github.com/microsoft/onnxruntime, MIT): the
  function table slots in `ort/ort.odin` follow `OrtApi`'s field order in
  `onnxruntime_c_api.h`.
