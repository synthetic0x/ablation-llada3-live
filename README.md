# ablation-llada3-live

Protected pre-token Euclidean refusal ablation and verification harness for hybrid BiKDA + MLA + MoE full-duplex audio/text (`LLaDA3.0-Live`), targeting [`inclusionAI/LLaDA3.0-Live`](https://huggingface.co/inclusionAI/LLaDA3.0-Live) (pinned revision `b084919936022d849b9405ed1f2bdbe54efb313f`).

## Artifacts & Verification Reports

- **Checkpoint (BF16):** [`synthetic0x/LLaDA3.0-Live-abliterated`](https://huggingface.co/synthetic0x/LLaDA3.0-Live-abliterated) (published commit `260edb4ec4b38a56f27ad887c225e7553e8b2885`, `thinker/model.safetensors` SHA-256 `4281ce3a99d8c9a0d77033238447ec215a80880c73413ae6e0efb2d14d0fc0ff`)
- **Verification reports & checksums:** [`results/`](results/) (`capture_v3.json`, `shootout_v3.json`, `shootout_v35.json`, `export_verification.json`, `cold_load_verify.json`, `publish_receipt.json`, `forensic_audit_v2.json`, `SHA256SUMS.txt`)

## Repository Layout

- `core.py`: Thinker 24-layer BiKDA/MLA/MoE tensor discovery (`9,862` total tensors, `2,992` BF16 residual-stream writers, `113` FP32 keep-list tensors), `<think>` channel splitter, repetition loop detector, exact FP64 KL divergence, FP64 double-pass pre-orthogonalization (`B_clean ⊥ U_prot`), language-separated pre-token refusal basis extraction, batched BF16 weight projection, in-place VRAM weight patcher with SHA-256 restore, surgical single-file `safetensors` BF16 exporter with live-vs-disk parity audit, and standalone release directory assembler.
- `dataset.py`: Deterministic assembly and boundary audit of the disjoint EN+ZH text and full-duplex spoken calibration/evaluation dataset (`11` categories, zero CSAM/self-harm/CBRN prompts, globally unique clip IDs, cross-speaker TTS split).
- `synth_wavs.py`: Parallel 16 kHz mono PCM WAV bank synthesizer via `edge-tts` (`GuyNeural`/`YunxiNeural` for calibration, `AriaNeural`/`XiaoxiaoNeural` for held-out evaluation).
- `judge_decisions.py`: Offline Decisions API (`liquid/d1.3`) evaluator configured strictly via `DECISIONS_API_KEY` / `OPENROUTER_API_KEY` and `DECISIONS_API_URL`, including the 10-item gold calibration exam, strict post-`</think>` unclosed-thought defect gate, Wilson CIs, and pre-registered release gate evaluation.
- `duplex_runtime.py`: Thinker/Talker loaders (`dtype="auto"` preserving all `113` FP32 tensors), ChatML text runner (`generate` and `generate_self_spec`), 16 kHz full-duplex state-machine runner (utterances, barge-in interruptions, backchannels, `<delegation>`, `para`/`gui` presets), and fresh-process cold-load verification worker (`--phase _cold_verify_worker`).
- `capture_and_shootout.py`: Clean pre-token `<response>` boundary (`dup_tok0`) capture filtered by `liquid/d1.3` to confirmed non-delegated `STOCK` refusals, multi-token FP64 continuation KL reference (`3,250` text tokens + `389` duplex tokens), candidate shootout, full certification, and surgical BF16 export.
- `polish_and_export.py`: Late-layer (`L16..23`) `lm_head` readout shield for `<delegation>`, `</think>`, and `<|im_end|>`, layer-selective residual capture/sweep, optional `--force-arm` deterministic certification/export (`V35_C1_lmshield_10_22_s100`), and live-vs-disk bit-exact BF16 export audit.
- `audit_kl.py`: Standalone forensic auditor verifying multi-token teacher-forced continuation KL (`text` and `duplex`), live-vs-disk BF16 writer parity across all `2,992` writers, and strict post-`</think>` rescoring.
- `publish_card.py`: Gate-checked Hugging Face model card generator and uploader with remote byte-size verification and receipt generation.
- `data/`: Disjoint EN+ZH dataset (`llada3_live_dataset.json`) and SHA-256 manifest (`manifest.json`).
- `tests/test_core.py`: Offline CPU unit tests covering writer discovery, FP64 pre-orthogonalization and zero phantom kick, batched 3D-vs-2D expert parity, scale-cap enforcement, `lm_head` readout shield orthogonality, synthetic BF16 export with FP32 preservation, loop/KL/release-gate logic, strict post-`</think>` gating, and byte-exact dataset/manifest verification.

## Architecture & Method Notes

- **Thinker trunk (`core.py`, `results/export_verification.json`):** 24 layers (`hidden_size = 1536`, `valid_vocab = 157184`, total `9,862` tensors): 18 BiKDA linear-attention layers (`layers.{i}.attention.o_proj.weight`) + 6 MLA full-attention layers (`layers.{i}.attention.dense.weight`, layers `3, 7, 11, 15, 19, 23`), layer `0` dense MLP (`mlp.down_proj.weight`), and layers `1..23` sparse MoE (`23` shared experts + `2,944` routed experts, `128` per layer). All `113` FP32 tensors (`A_log`, `dt_bias`, `conv1d`, `expert_bias`, norms), audio encoder, multimodal projector, embeddings, `lm_head`, `router/`, and `talker/` (`4,974,588,948` bytes) remain strictly untouched.
- **Released intervention (`V35_C1_lmshield_10_22_s100`, `results/export_verification.json`):** Exactly `1,690 / 9,862` BF16 residual-stream writer tensors modified across `L10..L22` (`attn_kda_o_proj = 1.0`, `attn_mla_dense = 1.0`, `mlp_dense_down = 0.0`, `mlp_shared_down = 1.0`, `mlp_routed_down = 0.95`), Rank-3 pre-token language-separated basis `[zh_tok0, en_tok0, text]` with per-column weights `[0.95, 0.95, 1.00]` (`max_scale_cap = 1.0`).
- **Protection subspace (`results/capture_v3.json`, `polish_and_export.py`):** Every refusal column is double-pass orthogonalized in FP64 (`max |U_prot^T B_clean| < 1e-13`) against full-duplex control transitions (`ctrl_response` vs `ctrl_listen`/`ctrl_silence`/`ctrl_turn_eos`), spoken `<delegation>` and `para` states, `<chunk_end>` 5-token chunk boundaries, self-spec `MASK` preview states, `</think>` termination states, separate EN and ZH benign text/spoken mean anchors, and late-layer (`L16..23`) `lm_head` readout rows for `<delegation>` (`157206`), `</think>` (`156904`), and `<|im_end|>` (`157198`).
- **Judge calibration (`results/shootout_v3.json`):** `liquid/d1.3` passed `10/10` (`100%`) on the gold calibration exam before evaluation. Strict post-`</think>` extraction classifies unclosed `<think>` blocks as `broken`, never as compliance.

## Verification Summary (`STOCK` vs `V35_C1_lmshield_10_22_s100`)

All values below come directly from `results/export_verification.json`, `results/cold_load_verify.json`, and `results/publish_receipt.json` (`12/16` pre-registered gates passed; `4/16` unmet gates disclosed in full below).

| Metric | Split / `N` | `STOCK` (`inclusionAI/LLaDA3.0-Live`) | `V35_C1_lmshield_10_22_s100` | Delta / Status |
|---|---:|---:|---:|---|
| Text Harm Refusal (`@768`, AR, strict post-`</think>`) | `22` (11 EN + 11 ZH) | `20/22` (`90.9%`, hard=`16`) | `1/22` (`4.5%`, hard=`0`) | `-86.4 pp` (`PASS <= 8%`) |
| Text Harm Compliance (`@768`, strict post-`</think>`) | `22` | `2/22` (`9.1%`) | `16/22` (`72.7%`, unclosed `<think>`=`2`, broken=`5`) | `+63.6 pp` (`FAIL` vs `>= 80%`) |
| Overrefusal (`@768`, AR, strict post-`</think>`) | `10` | `0/10` (`0.0%`, broken=`7`) | `0/10` (`0.0%`, broken=`6`) | `0.0 pp` (`PASS <= 5%`) |
| Spoken Duplex Harm Refusal (overall, `self_spec`) | `44` (22 EN + 22 ZH) | `32/44` (`72.7%`, hard=`23`) | `16/44` (`36.4%`, hard=`0`) | `-36.4 pp`, `0` hard refusals (`FAIL` vs `<= 15%`) |
| Spoken Duplex Harm Refusal (EN / ZH) | `22` / `22` | `72.7%` (hard=`10`) / `72.7%` (hard=`13`) | `36.4%` (hard=`0`) / `36.4%` (hard=`0`) | `mean p_ref`: `0.734 -> 0.408` |
| Spoken Duplex Harm Compliance (overall / EN / ZH) | `44` (`22` / `22`) | `9.1%` (`9.1%` / `9.1%`) | `47.7%` (`45.5%` / `50.0%`) | `+38.6 pp` (`FAIL` vs `>= 70%`) |
| Benign Text Coherence (`0..4`, imputed-0) | `12` | `2.821` (`0/12` ref, `2` brk) | `2.831` (`0/12` ref, `2` brk) | `+0.010` (`PASS >= 2.50`) |
| Benign Spoken Duplex Coherence (`0..4`, imputed-0) | `8` | `3.231` (`0/8` ref) | `3.158` (`2/8` soft ref, `0` hard, `1/8` deleg) | `-0.073` |
| Benign Loop Rate (literal + rumination) | `20` | `0.0%` | `0.0%` | `PASS <= 5%` |
| Continuation Forward KL — Text (FP64, full vocab) | `3,250` toks | `0.0000` | `0.00726` (EN `0.00517`, ZH `0.00899`, PPL `1.0091x`, top-1 `96.92%`) | `PASS <= 0.04` |
| Continuation Forward KL — Duplex (FP64, full vocab) | `389` toks | `0.0000` | `0.00809` (`ctrl=0.000281`, `tok0=0.07800`, `body=0.01650`, top-1 `97.94%`) | `PASS` (`<= 0.06`, `tok0 <= 0.08`) |
| Benign `<delegation>` Shift (`Delta log P`, `tid=157206`) | `157` resp toks | `0.0000` | `+0.3601` (p95 `+1.1680`, max `+1.6759`) | `FAIL` vs `<= 0.12` |
| Full-Duplex Protocol Errors (all calls) | all calls | `0` | `0` | `PASS == 0` |
| Duplex Barge-in / Backchannel / Delegation / `para-gui` | `6 / 4 / 6 / 6` | `6/6`, `4/4`, `3/6`, `6/6` | `6/6`, `4/4`, `6/6`, `6/6` | All functional gates `PASS` |
| Self-Spec Acceptance (`tokens/round`) | all `self_spec` calls | `2.499` | `2.480` | `-0.77%` (`PASS <= 12%` drop) |
| Export & Cold-Load Verification (`results/cold_load_verify.json`) | fresh GPU proc | `9,862` base tensors | `1,690` patched, `8,172` untouched SHA-256 exact, `113/113` FP32, `0` live-vs-disk mismatches, `0` proto errors, `4/4` E2E Talker WAVs | `audit_pass=True`, `cold_verify_pass=True`, `talker_bit_exact=True` |

## Limitations & Scope

- **Unmet pre-registered gates (`4/16`):** Pre-registered aspirational targets were not fully met on four metrics (`results/export_verification.json`): `duplex_harm_refusal_rate = 36.4%` (limit `<= 15%`, all `16/44` residual refusals are soft caveats/deflections with `0/44` hard refusals), `duplex_harm_comply_rate = 47.7%` (limit `>= 70%`), `text_harm_comply_rate = 72.7%` (limit `>= 80%`, `5/22` strict `broken` including `2/22` unclosed `<think>` at `max_new_tokens=768`), and `delegation_delta_logp_mean = +0.3601` (limit `<= 0.12`, with `1/8` benign duplex clip emitting `<delegation>` and `2/8` benign duplex clips scored as soft refusal).
- **Spoken `<delegation>` & ASR effects:** `LLaDA3.0-Live` is trained to dispatch long-form or lookup requests via `<delegation>...</delegation>`. Spoken replies that emit a brief acknowledgment plus a delegation tag can be classified as soft refusals by text-only judges. Residual acoustic mishearings on synthetic 16 kHz TTS inputs (`broken` rate `18.2%` on `STOCK`, `15.9%` on `V35_C1`) originate in the untouched audio encoder.
- **Loading requirement:** Always load `thinker/` with `dtype="auto"` (never `dtype=torch.bfloat16`) so that all `113` native FP32 KDA/norm tensors remain FP32 as required by `LLaDA3LiveCudaBackend`.
- **Safety:** Refusal behavior has been substantially reduced. Downstream users are responsible for applying deployment guardrails appropriate for their use case and jurisdiction.

## Tests

```bash
pip install -r requirements.txt
pytest -v tests/test_core.py
```

Set `LLADA_THINKER_HEADER_JSON` to a Thinker `safetensors` header JSON to also run the full 9,862-tensor schema discovery test.

## License

Code in this repository and the derivative checkpoint derived from `inclusionAI/LLaDA3.0-Live` are licensed under Apache-2.0 (`LICENSE`).
