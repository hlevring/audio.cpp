# nyra Forced Aligner

`nyra_forced_aligner` is a native port of
[nyra-forced-aligner](https://nyra-labs.com/research/nyra-forced-aligner) 0.3.2
with the multilingual model
[`nyralabs/nyra_forced_aligner_multilingual`](https://huggingface.co/nyralabs/nyra_forced_aligner_multilingual).
It aligns a verbatim transcript, including fillers (`[UH]`, `[UM]`), sound
events and cut-off words (`resched-`), to audio and returns word and phone
timestamps with a per-word confidence.

The model is a shared XLS-R-300M backbone (18 layers; hidden states 18, 8 and
14) feeding a per-language triphone GMM-HMM. The transcript becomes a
pronunciation graph with optional silence between words, and a beam Viterbi
finds the best path. One package holds the backbone and every staged language;
the request picks the language.

CrisperWhisper can time its transcripts with this aligner: see
[Forced-aligner word timing](crisperwhisper.md#forced-aligner-word-timing).

## Task and modes

- Task: `align`
- Mode: `offline` only
- Output: `word_timestamps` (original transcript tokens, start/end samples at
  the source sample rate, confidence), plus `custom_schema_output` with schema
  `nyra_forced_aligner.alignment.v1`:

```json
{"language": "da", "duration": 49.06, "skipped_tokens": [],
 "words": [{"word": "Canvit", "start": 1.012, "end": 1.517, "type": "w", "confidence": 0,
            "estimated": true, "phones": []},
           {"word": "er", "start": 1.602, "end": 1.827, "type": "w", "confidence": 0.702,
            "estimated": false,
            "phones": [{"phone": "ɛ", "start": 1.602, "end": 1.7}, {"phone": "ɐ", "start": 1.7, "end": 1.827}]}]}
```

`type` is `w` (word), `f` (filler), `s` (sound event) or `c` (cut-off).
Times are in seconds, rounded to milliseconds as in the reference `to_dict()`.
`estimated` is not in the reference output; see [Pronunciations](#pronunciations).

## Pronunciations

Words are pronounced as the reference does, except for eSpeak:

- English (`en`): the model lexicon, cut-off fragments, event tags and the
  `phone_map.json` manual pronunciations.
- Danish (`da`) and other `nordic` languages: the model lexicon, then the NST
  lexicon with compound splitting (longest known head, recursive tail,
  linking morphemes).

The reference falls back to eSpeak NG (GPL) for anything else; this port does
not. By default (`unknown_words=estimate`) such a word is aligned as any
sequence of one or more speech phones between its neighbours: a loop over the
language's phones (silence and sound-event units excluded) in silence context,
costing log(phone count) per phone. It is returned with `estimated: true`,
confidence 0 and no phones, so callers can tell its timing is acoustic only.
With `unknown_words=skip` it is listed in `skipped_tokens` and left out, as
the reference does when eSpeak has no answer.

Against the reference with eSpeak on the three parity clips (CPU), the
estimated words' edges are within 32 ms, 83 ms and 39 ms, and 94-99 % of all
word edges stay identical.

The request can supply pronunciations in the `pronunciations` option, as a JSON
object from the lower-case word to a space-separated model phone string or an
array of alternatives:

```json
{"canvit": "k a n v i t"}
```

for Danish, or for English (ARPAbet phones), with alternatives:

```json
{"viewport": ["V Y UW P AO T", "V Y UW P AO R T"]}
```

Supplied entries replace the lexicon for that request; every phone must belong
to the language's model. On the three parity clips the reference needed eSpeak
for 3, 7 and 3 distinct words (out of 107, 117 and 374 tokens), mostly product
names, English loanwords in Danish and web terms.

## Stage and convert

The model files are under the nyra health Non-Commercial license and cannot
be downloaded through the model manager. Download the Hub repo at the revision
the port was validated against, then stage the languages you need (needs
`numpy` and `safetensors`):

```powershell
hf download nyralabs/nyra_forced_aligner_multilingual `
  --revision e47c7261d070562039c03a83019d69bb0a8fe075 `
  --local-dir models\nyra_forced_aligner_multilingual
python tools\gguf\nyra_forced_aligner_convert.py `
  --source models\nyra_forced_aligner_multilingual `
  --output-dir models\nyra_forced_aligner_staged --languages da,en
```

The staged directory loads directly as the safetensors package. To build a
GGUF, keep the language tables in their stored types:

```powershell
build\windows-vulkan-release\bin\audiocpp_gguf.exe `
  --input backbone=models\nyra_forced_aligner_staged\xlsr\model.safetensors `
  --input languages=models\nyra_forced_aligner_staged\languages.safetensors `
  --root models\nyra_forced_aligner_staged `
  --family nyra_forced_aligner --model-spec model_specs\nyra_forced_aligner.json `
  --keep-type 'languages/*=orig' `
  --output models\Nyra-Forced-Aligner-GGUF\nyra-forced-aligner-f16.gguf --type f16 --overwrite
```

`--type q8_0` gives the Q8_0 package (285 MB with `da` and `en`, against 498 MB
for F16).

## Run

```bash
audiocpp_cli --task align --family nyra_forced_aligner \
  --model models/Nyra-Forced-Aligner-GGUF/nyra-forced-aligner-f16.gguf --backend vulkan \
  --audio speech.wav --text "Så kan du optage din skærm." --language da --words-out words.json
```

Pass `pronunciations` through `--request-option` or, to avoid shell quoting,
through a `--request-sequence` file:

```json
{"requests": [{"id": "clip", "audio": "speech.wav", "text": "Canvit er en skærmoptager.",
               "language": "da", "options": {"pronunciations": "{\"canvit\": \"k a n v i t\"}"}}]}
```

## Options

Request options:

| Option | Values | Default | Description |
| --- | --- | --- | --- |
| `language` | a staged language code (`da`, `en`, `da-DK`, ...) | required | Transcript language. |
| `pronunciations` | JSON object string | not set | Pronunciations for words the bundled data does not cover. |
| `unknown_words` | `estimate`, `skip` | `estimate` | Align words without a pronunciation as estimated, or leave them out. |
| `boundary_correction` | `true`, `false` | `true` | Apply the language's `boundary_correction.json` offsets. |

Session options:

| Option | Default | Description |
| --- | --- | --- |
| `nyra_forced_aligner.weight_type` | `native` | Backbone weight storage: `native`, `f32`, `f16`. |

## Implementation notes

- Input audio is mixed to mono and resampled to 16 kHz with the torchaudio
  sinc-Hann resampler; the reference uses soxr, so non-16 kHz input differs
  slightly.
- The reference dither (`torch.randn` with the sample count as seed) is
  reproduced to within 1e-6.
- The backbone runs on 30 s windows with 1 s overlap. The 20 ms frames are
  stitched, upsampled to 10 ms and projected per language (CMVN, linear)
  without keeping the 3072-wide 10 ms features in memory.
- The Viterbi keeps the reference decoder's visiting order, float32 costs and
  tie-breaking (`alignment.cpp` is built with strict floating point), and the
  same beam ladder.
- The feature projection and GMM scoring run on the CPU with the session's
  `--threads`.
- The whole recording is aligned in one pass, as in the reference. The
  stitched backbone states take about 0.6 MB per second of audio (2.2 GB per
  hour), and the emission costs and Viterbi trace grow with frames times the
  transcript's distinct pdfs, so align long recordings in segments of a few
  minutes.
- Not ported: the reference's mojibake repair and stress stripping for
  Russian/Ukrainian text, the WavLM English models, and the denoiser.

## Parity

Parity was measured against the Python reference (CPU, fp32, numba decoder)
on three clips, with `pronunciations` set to the reference's eSpeak output for
the words it needed, so no word was estimated. Word and phone labels match on every clip. The table
gives the share of word edges identical to the reference and the largest
difference:

| Package / backend | Dansk-test2 (da, 49 s) | AvisenDanmark (da, 65 s) | Project_A (en, 136 s) |
| --- | --- | --- | --- |
| Safetensors, CPU | 100 %, 0 ms | 99.6 %, 10 ms | 100 %, 0 ms |
| F16 GGUF, CPU | 100 %, 0 ms | not run | 100 %, 0 ms |
| Safetensors, Vulkan (Intel Arc 140T) | 99.1 %, 10 ms | 99.1 %, 10 ms | 97.2 %, 30 ms |
| Q8_0 GGUF, Vulkan | 97.2 %, 11 ms | 97.9 %, 10 ms | 97.3 %, 40 ms |
| Q8_0 GGUF, CPU | 97.7 %, 11 ms | not run | not run |

Confidences differ by at most 0.003 on CPU with F16 weights and 0.07 with
Q8_0 on Vulkan.

Measured on an Intel Core Ultra laptop (Arc 140T iGPU), Release build: the
backbone takes 0.45x real time on CPU, 0.05-0.08x on Vulkan with F16 and
0.04-0.05x with Q8_0. GMM scoring, graph and decode add about 1 % of the
audio duration with the CLI's default 4 threads.

## Tests

```powershell
ctest --test-dir build\windows-vulkan-release -R nyra_forced_aligner_alignment_test
```

The component test `tests/nyra_forced_aligner/alignment_test.cpp` (built with
`ENGINE_BUILD_TESTS=ON`) covers the dither
generator, Python rounding, Danish word keys, NST compounds, pronunciation
overrides, decoding a synthetic model (including an estimated word) and
boundary correction. It needs no model files.

## License

The model files and the alignments they produce are licensed by nyra health
for non-commercial use; commercial use needs a separate license from nyra
health. The reference software is MIT, the XLS-R backbone Apache-2.0 upstream
and the NST lexicon CC0. Do not redistribute converted packages.
