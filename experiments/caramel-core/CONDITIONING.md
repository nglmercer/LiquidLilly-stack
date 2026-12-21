# Caramel conditioning and GGUF layout

Run `./convert_caramel.py` for `/tmp/caramel-gguf-out/caramel-f32.gguf`.
Allow 4.6 GB free. On Linux with limited disk, `./convert_caramel.py --zstd`
uses an anonymous RAM file for the same GGUF and verification, then writes
and tests `caramel-f32.gguf.zst` in that directory. Use `zstd -d` to unpack
on a volume with space. Both Python scripts use the LiquidLilly venv via
their shebangs and disable bytecode writes to the imported repositories.

## Reading the file

The architecture is `caramel`. The standard architecture fields describe
the base LM. Read the original UTF-8 strings `caramel.config.json` and
`caramel.tokenizer.json` for the full model settings and tokenizer.
The maximum length is 8192. The reference allocates 512 slots. Shapes
below and in the converter's final listing are contiguous Torch order.
Reverse axes for ggml dimensions without transposing the bytes.

* Model keys match the Python weights after fusion. In all 42 layers concatenate
  Q, K, V in that order along output rows into `self_attn.qkv.weight`,
  and gate, up into `mlp.gate_up.weight`. Replace only the prefix
  `feat_decoder.estimator.decoder.` with `flow.decoder.` to fit the 63-byte
  ggml name limit. Keep `.weight` and `.bias` even where the flow fixture
  abbreviates them to `.w` and `.b`.
* `vocoder.` precedes each Vocoder.w key. For rank three, source axes become
  (2,0,1) for up_w and (0,2,1) otherwise. This includes Snake parameters.
  One-dimensional biases keep their shape. The 145 results match the
  C++ manifest. An optional yield checkpoint would use `yield.` plus its key.
* `voices.` precedes each original voice key. There are five per profile,
  including a 64-element vec unused by condition. The K/V banks drop the
  singleton take axis for ggml's four-axis limit. No data is reordered.

## Fresh stream

1. The trajectory uses CPU, graph off, seven flow steps, no onset twin,
   `car.BF = torch.float32`, global seed 0. VoiceStream starts with empty
   history, no plan, zero samples and stable=0. A separate CPU generator
   seeded 697 draws one standard normal [512,1,4,64] block per 512 slots,
   concatenated along axis 0. The optional onset twin gets seed+1.
   The bank is separate from engine.noise until rendering. start() resets
   vocoder histories and zeros cond [1,4,64] and context [1,2,1024].
   The fresh allocation already zeroed h and res [1,1,2048], speech,
   noise, pos and caches. start() alone does not clear these.
2. update passes text, tone and empty history to condition. Reject blank
   input. Collapse whitespace with Python split and space-join. For a
   nonempty STYLES string prepend it in parentheses with no separator.
   Normal adds nothing. Split retaining literal pause markers. Map
   `<p:200>`, `<p:500>`, `<p:900>` to 73442, 73443, 73444 respectively.
   Trim each other part, skip empty parts, and use the embedded tokenizer
   with add_special_tokens=false. Prepend 1 and append 101 once per utterance.
   “Hi there, how are you?” gives `[1, 12870, 1887, 59342, 1980, 1502, 1449, 74, 101]`.
3. Python selects caramel-2-female. Its bk/bv are base keys/values,
   rk/rv residual keys/values. There is no sk. Source shape is
   [layers,1,2,offset,128], with 14 base or 4 residual layers. Read offset
   from bk axis 3 (GGUF Torch order axis 2). Female has 61 rows, male 36.
   Cache layout is [layers,2,1,2,capacity,128] with K then V on axis 1.
   Copy each layer and head to [0,offset), respecting the larger destination
   stride. These are ready-to-use KVs, including the base key rotation.
4. Set prompt_end = offset + previous count, end = prompt_end + token count,
   n = end + history count. Reject n >= capacity before writes. For this run
   prompt_end=61 and end=n=70. Gather rows from
   `base_lm.embed_tokens.weight` into [1,9,2048]. Run the base stack for
   absolute positions 61 through 69. Each layer writes its new K,V rows
   before attention. Query p sees keys 0 through p inclusive. Slice to end
   or mask all future slots. Use 16 query heads, two KV heads, width 128,
   scale 1/sqrt(128), RMS epsilon 1e-5. For base Q and K rotate the two
   64-channel halves with angle p * rope_theta^(-j/64) / rope_short_factor[j]
   at j=0..63. Residual uses no RoPE.
5. Use all final normalized base rows H directly. Project [H,zeros_like(H)]
   concatenated along features through fusion_concat_proj including bias.
   Run the residual stack on those rows with the same positions and mask.
   Save the last rows of H and normalized residual output as h and res.
   Text skips FSQ and the speech encoder. Both caches now contain [0,70).
   Set engine.pos and stream.position to 70, the next write. cond and
   context remain zero. The first render copies noise bank row 0.

## Continuations and updates

condition refreshes the bank prefix on every call. prepare_previous
assimilates concatenated prior-turn speech embeddings at [offset,prompt_end)
with count=prompt_end. This happens before text when previous is present
and reuse_prompt is false. True assumes those exact rows were prepared
already and still reserves them. StreamingVoice keeps at most the last eight
prior patches and reuses them when prepared or after the first plan.

History contains committed speech embeddings from this turn. After text,
re-assimilate all of them at [end,n) with count=n, replacing h/res with
the last history state. Speech assimilation uses FSQ and fuses quantized
base output with speech. Text length shifts history positions, so reusing
old history KVs would change attention. Ignore stale rows beyond n.
No update rewinds the vocoder, latent, noise index or samples. Unchanged
plans are skipped. With positive stable, VoiceStream also defers same-tone
space-separated extensions while history length is below stable.

## Reference and ggml coverage

Run `./gen_ref_cond.py`. It instruments the actual VoiceStream call.
`conditioning/manifest.json` describes raw C-order little-endian arrays
(f4 float32, i4 int32). pre_* follows start, prefix_* captures the copied
bank slices, mask uses 1 for allowed and 0 for blocked, rope stores cosine
then sine. The trace includes token IDs, positions, embeddings, both full
stack outputs, fusion input and projected residual input, cond_* after
conditioning including full caches, and the complete voice_noises bank.
For ggml additive masks translate allowed to 0 and blocked to negative infinity.
The script compares against /tmp/caramel-ref/traj and checks cache boundaries.

I estimate over 99% of dense arithmetic is reusable. Both stacks and fusion
already exist, accounting for all 18 transformer layers. The encoder is
only needed when producing speech. The six-row assimilation test fills
from zero and step tests a single indexed write. Neither tests nine
simultaneous indexed writes after a 61-row prefix. The C++ conditioning
path itself remains unverified. New work includes GGUF loading, tokenizer
integration, embedding lookup, prefix copying, absolute positions and
multi-row masks, bypassing FSQ for text, and prompt/history management.
The arithmetic estimate says little about the effort of that integration.
