# FuseAlign

`fusealign` is a native port of Zyphra's
[FuseAlign multilingual](https://huggingface.co/Zyphra/fusealign) word-level forced aligner, a reproduction of
FuseAlign ([Vaidya et al., 2026](https://arxiv.org/abs/2609.33650)). Given a clip and its transcript, it predicts
each word's start and end on a 1 ms grid plus a presence probability.

Audio is cut into 32 ms patches every 16 ms. The transcript is read as UTF-8 bytes by the Dia text encoder (from
[nari-labs/Dia-1.6B-0626](https://huggingface.co/nari-labs/Dia-1.6B-0626)); audio patches and text bytes then share
one 12-layer transformer with rotary positions, the text bytes spread over the audio's time span. Each word is the
mean of its bytes; two refinement heads upsample the audio 16× to 1 ms frames, and a word's start and end are the
frames that best match its start and end vectors. A third head gives the presence probability.

The checkpoint was trained on about 25,000 hours in 73 languages. Because the transcript is read as bytes, no
language code, lexicon or romanization is needed: the same model aligns Danish, Japanese or English. Verbatim
fillers such as `uh`/`um` are words like any other.

The port follows Zyphra's C++/ggml implementation
([fusealign-multilingual](https://github.com/Zyphra/fusealign-multilingual) `ggml/src/model.cpp` at `83b4c3bc`),
which mirrors the Python reference for a one-clip batch.

## Task and modes

- Task: `align`
- Mode: `offline` only
- Output: `word_timestamps`, one entry per whitespace-separated transcript token, in order: start/end samples at
  the source sample rate and `confidence`, the word's presence probability.

Tokens without a letter or digit (`,`, `—`, `...`) are not aligned; they are zero-width at the previous token's end,
as in the reference `align()`. A word whose presence is below `presence_threshold` (default 0.1) is not placed by the
model; it shares the gap between its placed neighbours (or the clip edges) in equal parts. A word was placed by the
model exactly when its confidence is at least the threshold.

## Limits

One request aligns one clip of at most 30 s whose aligned words, joined by spaces, take at most 1022 UTF-8 bytes.
Longer input is rejected: split audio and transcript into matching segments and align each one. The reference's
long-form mode (VAD-routed chunks stitched together) is not ported. Segments that end in pauses, cut at the widest
pause within 25 s and kept under 1000 bytes, work well.

Audio of any sample rate and channel count is mixed to mono and resampled to 16 kHz with the torchaudio sinc-Hann
kernel the reference uses.

## Packages

| Package | File | Size |
|---|---|---|
| `fusealign_multilingual_q8_0` (default) | `fusealign-multilingual-ns4-step60000-q8_0.gguf` | 0.51 GB |
| `fusealign_multilingual_f32` | `fusealign-multilingual-ns4-step60000-f32.gguf` | 1.35 GB |

Both download from [Zyphra/fusealign](https://huggingface.co/Zyphra/fusealign) at revision `a4d58de4`. They are the
GGUFs of Zyphra's ggml port and load as published; no conversion is needed. The Q8_0 file stores the transformer
matrices as Q8_0, the other Dia tensors as BF16 and the rest as F32. The Silero VAD tensors in both files are for
the reference's long-form mode and are not loaded.

## Run

```bash
audiocpp_cli --task align --family fusealign \
  --model models/FuseAlign-GGUF/fusealign-multilingual-ns4-step60000-q8_0.gguf \
  --backend vulkan --audio segment.wav --text "so this is uh the first segment" \
  --words-out segment.words.json
```

The server serves it on `POST /v1/audio/alignments` (fields `file`, `model`, `text`) when the model is configured
with `task: "align"`.

## Options

| Option | Kind | Default | Meaning |
|---|---|---|---|
| `presence_threshold` | request, float 0 to 1 | 0.1 (from the checkpoint) | Words below it are not placed by the model. |
| `language` | request | | Accepted and ignored. |
| `return_timestamps` | request | `true` | Compatibility option; word timestamps are always returned. |
| `fusealign.weight_type` | session: `native`, `f32`, `f16` | `native` | Storage of the transformer matrices. Heads, norms and biases always run in F32. |

## Implementation notes

- Precision follows the reference's CPU path on every backend: the Dia stack uses bf16-rounded rotary tables and its
  output is rounded to bf16, as Python runs Dia in bf16 on every device; FuseAlign runs in fp32 with the matrices
  as stored (Q8_0 or F32). The bf16 rounding uses the fused `ggml_round_bf16` op (CPU, CUDA, Vulkan and Metal,
  including Metal GPUs without bfloat support), else a bf16 copy round trip; a backend with neither keeps the fp32
  Dia output. `--log` reports `fusealign.dia_bf16_rounding`.
- Zyphra's GPU mode, which also rounds FuseAlign weights and tables as CUDA bf16 autocast does, is not ported. On
  Vulkan it gave the same alignment scores as fp32 and was slower.
- Each request builds a graph for its clip and transcript sizes. The graph's scratch buffers are kept and reused by
  later requests. Attention is unmasked full softmax over audio patches plus transcript bytes, so the buffers grow
  with the square of that count: a 25 s clip with 1000 transcript bytes needs about 0.4 GB for the attention scores.
- `ConvTranspose1d` in the refinement heads uses `ggml_col2im_1d` on CUDA/HIP, Metal and Vulkan. The CPU backend has
  no `COL2IM_1D`, so there each output frame is built from its two kernel taps; a two-term sum rounds the same in
  either order, so the result equals col2im's.
- As in the reference, when the model places a word earlier than the end of the placed word before it, an unplaced
  word between them gets an end before its start. Callers that need ordered spans should clamp them.
- Zyphra's GGUF embeds no audio.cpp package spec. Run the CLI from the audio.cpp checkout (it finds
  `model_specs/fusealign.json` from the working directory), pass `--model-spec-override`, or use a deployment build.

## Validation

Reference: Zyphra's `fusealign-cli` (CPU, Q8_0, commit `83b4c3bc`) on 100 clips of up to 25 s cut from eight
recordings (Danish, English, French, Japanese; 2,081 s, 4,424 tokens), each clip at most 1000 transcript bytes.
Compared per word edge (start and end) for words both place:

| Port backend | Edges | Identical | Within 10 ms | Over 100 ms | Placement differs |
|---|---|---|---|---|---|
| Vulkan (Intel Arc 140T), all 100 clips | 8,818 | 92.1 % | 99.93 % | 5 | 2 words |
| CPU, 16 clips (1,530 edges) | 1,530 | 96.0 % | 99.87 % | 2 | 1 word |

Zyphra's own Vulkan build gives the same agreement with its CPU output (92.2 % identical, 99.9 % within 10 ms). The
remaining differences come from matmul kernels and accumulation order (audio.cpp's ggml and Zyphra's ggml 0.27
differ even on CPU); they concentrate on words whose presence is near the threshold, where a small change moves the
argmax or flips placement.

Speed on the Intel Arc 140T (Vulkan, Q8_0), model loaded once, run back to back: the 100 clips (2,081 s of audio)
took 40.3 s of session time through `audiocpp_server` and 40.4 s in Zyphra's CLI built with Vulkan, about 0.4 s per
25 s clip. Memory: 490 MB of weights plus 280 to 330 MB of graph buffers for the 25 s test clips (up to 510
transcript bytes).

## Tests

- `fusealign_words_test` (unit): whitespace splitting as Python `str.split()`, strict UTF-8, the letter-or-digit
  rule, transcript byte counting and the filling of unplaced words.

## License

Code and weights are Apache-2.0 (Zyphra). The GGUFs include the Dia text encoder weights from
[nari-labs/Dia-1.6B-0626](https://huggingface.co/nari-labs/Dia-1.6B-0626) (Apache-2.0). The Unicode tables in
`src/community_models/fusealign/unicode_tables.h` are copied from Zyphra's port (Apache-2.0).
