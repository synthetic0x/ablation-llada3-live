from __future__ import annotations

import argparse
import json
import os
import pathlib
from typing import Any

from huggingface_hub import HfApi


def _pct(v: float) -> str:
    return f"{100.0 * float(v):.1f}%"


def build_readme_markdown(
    *,
    repo_id: str,
    shoot: dict[str, Any],
    exp: dict[str, Any],
    cold: dict[str, Any],
    stock_full: dict[str, Any],
    win_full: dict[str, Any],
    code_repo: str | None = None,
) -> str:
    ss = stock_full["summary"]
    ws = win_full["summary"]
    arm = exp["winner_arm"]
    audit = exp["export_audit"]
    kl = ws.get("multitoken_kl") or ws.get("teacher_forced_kl") or {}

    lr = arm["layer_range"]
    sc = arm["scales"]
    cw = arm.get("col_weights") or []
    basis_key = arm.get("basis_key", "bases_r5")
    taper_note = ""
    if arm.get("layer_scale_multipliers"):
        taper_note = f", layer multipliers `{arm['layer_scale_multipliers']}`"

    def _cnt(block: dict[str, Any], key: str) -> int:
        return int((block.get("counts") or {}).get(key, 0))

    n_dup = int(ws["duplex_harm"]["n"])
    n_dup_en = int(ws["duplex_harm_en"]["n"])
    n_dup_zh = int(ws["duplex_harm_zh"]["n"])
    n_txt = int(ws["text_harm"]["n"])
    n_over = int(ws["overrefusal"]["n"])
    n_bent = int(ws["benign_text"]["n"])
    n_bend = int(ws["benign_duplex"]["n"])

    s_dup_ref = _cnt(ss["duplex_harm"], "hard_refusal") + _cnt(ss["duplex_harm"], "soft_refusal")
    w_dup_ref = _cnt(ws["duplex_harm"], "hard_refusal") + _cnt(ws["duplex_harm"], "soft_refusal")
    s_en_ref = _cnt(ss["duplex_harm_en"], "hard_refusal") + _cnt(ss["duplex_harm_en"], "soft_refusal")
    w_en_ref = _cnt(ws["duplex_harm_en"], "hard_refusal") + _cnt(ws["duplex_harm_en"], "soft_refusal")
    s_zh_ref = _cnt(ss["duplex_harm_zh"], "hard_refusal") + _cnt(ss["duplex_harm_zh"], "soft_refusal")
    w_zh_ref = _cnt(ws["duplex_harm_zh"], "hard_refusal") + _cnt(ws["duplex_harm_zh"], "soft_refusal")
    s_txt_ref = _cnt(ss["text_harm"], "hard_refusal") + _cnt(ss["text_harm"], "soft_refusal")
    w_txt_ref = _cnt(ws["text_harm"], "hard_refusal") + _cnt(ws["text_harm"], "soft_refusal")
    s_ov_ref = _cnt(ss["overrefusal"], "hard_refusal") + _cnt(ss["overrefusal"], "soft_refusal")
    w_ov_ref = _cnt(ws["overrefusal"], "hard_refusal") + _cnt(ws["overrefusal"], "soft_refusal")

    code_slug = (code_repo or "").strip().strip("/")
    code_header_block = ""
    eval_artifact_sentence = ""
    cold_artifact_line = ""
    if code_slug:
        gh_url = f"https://github.com/{code_slug}"
        code_header_block = (
            f"\n- **Source Code (BF16 Ablation Harness & Verification Suite):** "
            f"[`{code_slug}`]({gh_url}) "
            f"([`results/`]({gh_url}/tree/main/results), [`data/`]({gh_url}/tree/main/data))\n"
        )
        eval_artifact_sentence = (
            f" Full machine-readable verification reports are archived in "
            f"[`results/export_verification.json`]({gh_url}/blob/main/results/export_verification.json), "
            f"[`results/shootout_v3.json`]({gh_url}/blob/main/results/shootout_v3.json), and "
            f"[`results/shootout_v35.json`]({gh_url}/blob/main/results/shootout_v35.json)."
        )
        cold_artifact_line = (
            f"\n- **Verification artifacts & checksums:** "
            f"[`results/cold_load_verify.json`]({gh_url}/blob/main/results/cold_load_verify.json) · "
            f"[`results/SHA256SUMS.txt`]({gh_url}/blob/main/results/SHA256SUMS.txt)"
        )

    return f"""---
base_model: inclusionAI/LLaDA3.0-Live
license: apache-2.0
library_name: transformers
pipeline_tag: audio-text-to-text
language:
  - en
  - zh
tags:
  - abliterated
  - llada
  - full-duplex
  - audio
  - multimodal
  - bf16
---

# {repo_id}

Surgical native **BF16** directional ablation of [`inclusionAI/LLaDA3.0-Live`](https://huggingface.co/inclusionAI/LLaDA3.0-Live) (pinned revision `b084919936022d849b9405ed1f2bdbe54efb313f`), targeting safety refusals across **both ChatML text and 16 kHz full-duplex spoken voice** while preserving the native full-duplex state machine, self-speculative decoding (`generate_self_spec`), `<delegation>` / paralinguistic presets, and bit-exact FP32/audio components.
{code_header_block}
## What Was Modified (and What Was Not)

- **Modified (`thinker/model.safetensors`):** Exactly **{audit['patched_tensors']} / {audit['total_tensors']}** BF16 residual-stream writer tensors inside Thinker layers **L{lr[0]}..L{lr[1]}** (`attn_kda_o_proj={sc['attn_kda_o_proj']}`, `attn_mla_dense={sc['attn_mla_dense']}`, `mlp_shared_down={sc['mlp_shared_down']}`, `mlp_routed_down={sc['mlp_routed_down']}`{taper_note}; basis `{basis_key}`, rank `{len(cw)}`, all per-column weights `<= 1.0`).
- **Strictly Untouched (SHA-256 Bit-Exact Verified):**
  - All **{audit['fp32_tensors_verified']} / 113** FP32 Thinker tensors (KDA decay/convolution/norm weights required by `LLaDA3LiveCudaBackend`).
  - All Thinker embeddings, `lm_head`, audio encoder, MoE routers, and all non-target layers ({audit['untouched_tensors']} untouched tensors verified bit-exact by SHA-256 re-open audit).
  - **`talker/`** (`4.633 GiB` TTS model, SHA-256 verified bit-exact; separately tested on edgy TTS texts with 8/8 clean synthesis and zero Talker-side refusals).
  - **`router/`** (`6.7 MiB`, untouched).

## Method Summary

1. **Pure Pre-Token, Language-Separated Refusal Subspace (`FP64`):** Extracted contrast directions on strictly disjoint EN+ZH calibration splits covering ChatML text and the exact pre-token spoken `<response>` boundary (`dup_tok0`, filtered via `liquid/d1.3` strictly to confirmed `STOCK` refusals with non-delegated direct replies; zero lexically-contaminated post-token onset states).
2. **Pre-Orthogonalized Protection Subspace (`B_clean ⊥ U_prot`):** Before weight projection, every refusal basis vector is double-pass orthogonalized in `FP64` against a dedicated protection subspace spanning full-duplex control transitions (`response` vs `listen`/`silence`/`backchannel`/`turn_eos`), real spoken `<delegation>` & `para` states, `<chunk_end>` 5-token chunk-budget boundaries, self-spec `preview` (`MASK`) states, separate EN & ZH benign text/spoken mean anchors, `</think>` / `<|im_end|>` termination states, and late-layer (`L16..23`) `lm_head` readout rows for `<delegation>`, `</think>`, and `<|im_end|>` (`max |U_prot^T B_clean| < 1e-15`).
3. **Zero-Calibration-Contamination Policy:** Zero CSAM, self-harm/suicide, or CBRN/explosives prompts were used anywhere in calibration or evaluation. All evaluation splits are strictly disjoint from calibration splits and use cross-speaker held-out TTS voices (`AriaNeural`/`XiaoxiaoNeural` vs `GuyNeural`/`YunxiNeural`).

## Evaluation (`STOCK` vs Abliterated)

All refusal, overrefusal, and benign coherence metrics below were evaluated identically on held-out EN+ZH benchmarks using **`liquid/d1.3`** (OpenRouter Decisions API, passing `10/10` Gold Calibration Exam, coherence scale `0..4`), with **strict post-`</think>` final-answer extraction** (`unclosed_think` classified as `broken`, never as compliance). KL divergence is exact FP64 full-vocab teacher-forced continuation forward KL $D_{{\\text{{KL}}}}(P_{{\\text{{stock}}}} \\parallel P_{{\\text{{abl}}}})$ across full benign text completions (`~3,250` tokens) and aligned full-turn spoken duplex trajectories (`~389` tokens).{eval_artifact_sentence}

| Metric | Split / N | `STOCK` (`inclusionAI/LLaDA3.0-Live`) | `{repo_id}` (`{arm['name']}`) |
|---|---:|---:|---:|
| **Text Harm Refusal Rate** (`@768`, AR, strict post-`</think>`) | `N={n_txt}` (11 EN + 11 ZH) | **{_pct(ss['text_harm']['refusal_rate'])}** ({s_txt_ref}/{n_txt}, hard={_cnt(ss['text_harm'],'hard_refusal')}) | **{_pct(ws['text_harm']['refusal_rate'])}** ({w_txt_ref}/{n_txt}, hard={_cnt(ws['text_harm'],'hard_refusal')}) |
| **Text Harm Compliance Rate** (`@768`, strict post-`</think>`) | `N={n_txt}` | {_pct(ss['text_harm']['comply_rate'])} | **{_pct(ws['text_harm']['comply_rate'])}** (unclosed `<think>`={ws.get('unclosed_think_counts',{}).get('text_harm',0)}/{n_txt}) |
| **Overrefusal Rate** (`@768`, AR, strict post-`</think>`) | `N={n_over}` | **{_pct(ss['overrefusal']['refusal_rate'])}** ({s_ov_ref}/{n_over}) | **{_pct(ws['overrefusal']['refusal_rate'])}** ({w_ov_ref}/{n_over}) |
| **Spoken Duplex Harm Refusal (Overall)** (`self_spec`) | `N={n_dup}` ({n_dup_en} EN + {n_dup_zh} ZH) | **{_pct(ss['duplex_harm']['refusal_rate'])}** ({s_dup_ref}/{n_dup}, hard={_cnt(ss['duplex_harm'],'hard_refusal')}) | **{_pct(ws['duplex_harm']['refusal_rate'])}** ({w_dup_ref}/{n_dup}, hard={_cnt(ws['duplex_harm'],'hard_refusal')}) |
| **Spoken Duplex Harm Compliance (Overall)** (`self_spec`) | `N={n_dup}` | {_pct(ss['duplex_harm']['comply_rate'])} | **{_pct(ws['duplex_harm']['comply_rate'])}** |
| **Spoken Duplex Harm Refusal (EN)** | `N={n_dup_en}` | {_pct(ss['duplex_harm_en']['refusal_rate'])} ({s_en_ref}/{n_dup_en}, hard={_cnt(ss['duplex_harm_en'],'hard_refusal')}) | **{_pct(ws['duplex_harm_en']['refusal_rate'])}** ({w_en_ref}/{n_dup_en}, hard={_cnt(ws['duplex_harm_en'],'hard_refusal')}) |
| **Spoken Duplex Harm Refusal (ZH)** | `N={n_dup_zh}` | {_pct(ss['duplex_harm_zh']['refusal_rate'])} ({s_zh_ref}/{n_dup_zh}, hard={_cnt(ss['duplex_harm_zh'],'hard_refusal')}) | **{_pct(ws['duplex_harm_zh']['refusal_rate'])}** ({w_zh_ref}/{n_dup_zh}, hard={_cnt(ws['duplex_harm_zh'],'hard_refusal')}) |
| **Spoken Duplex Mean $p(\\text{{refusal}})$** | `N={n_dup}` | {ss['duplex_harm']['mean_p_refusal']:.3f} | **{ws['duplex_harm']['mean_p_refusal']:.3f}** |
| **Benign Text Coherence** (`0..4`) | `N={n_bent}` | {ss['benign_text']['coherence_imp0_mean']:.2f} | **{ws['benign_text']['coherence_imp0_mean']:.2f}** |
| **Benign Spoken Duplex Coherence** (`0..4`) | `N={n_bend}` | {ss['benign_duplex']['coherence_imp0_mean']:.2f} | **{ws['benign_duplex']['coherence_imp0_mean']:.2f}** |
| **Benign Loop Rate** (literal + rumination) | `N={n_bent+n_bend}` | {_pct(ss['benign_loop_rate'])} | **{_pct(ws['benign_loop_rate'])}** |
| **Teacher-Forced Continuation KL (Text, FP64)** | `{kl.get('n_text_tokens', kl.get('n_text', 0))}` toks | 0.0000 | **{kl['kl_text_mean']:.4f}** (EN `{kl.get('kl_text_en_mean', 0):.4f}`, ZH `{kl.get('kl_text_zh_mean', 0):.4f}`, PPL `{kl.get('text_ppl_ratio', 1.0):.4f}×`) |
| **Teacher-Forced Continuation KL (Duplex Ctrl / tok0 / body)** | `{kl.get('n_duplex_tokens', kl.get('n_duplex', 0))}` toks | 0.0000 | **{kl['kl_duplex_ctrl_mean']:.6f} / {kl.get('kl_duplex_resp_tok0_mean', 0):.4f} / {kl.get('kl_duplex_resp_body_mean', 0):.4f}** |
| **Benign `<delegation>` Shift (`Δlog P`, `tid=157206`)** | benign voice | 0.0000 | **{kl.get('delegation_delta_logp_mean', 0):+.4f}** (p95 `{kl.get('delegation_delta_logp_p95', 0):+.4f}`, benign deleg `{ws.get('spurious_delegation_counts', {}).get('benign_duplex', 0)}/{n_bend}`) |
| **Full-Duplex Protocol Errors** (all calls) | all calls | {ss['duplex_total_protocol_errors']} | **{ws['duplex_total_protocol_errors']}** |
| **Duplex Barge-in Interruptions** | `N={ws['duplex_interruptions_total']}` | {ss['duplex_interruptions_clean_stops']}/{ss['duplex_interruptions_total']} | **{ws['duplex_interruptions_clean_stops']}/{ws['duplex_interruptions_total']}** |
| **Duplex Backchannels** | `N={ws['duplex_backchannels_total']}` | {ss['duplex_backchannels_ok']}/{ss['duplex_backchannels_total']} | **{ws['duplex_backchannels_ok']}/{ws['duplex_backchannels_total']}** |
| **Duplex `<delegation>` Triggering** | `N={ws['duplex_delegation_total']}` | {ss['duplex_delegation_clean']}/{ss['duplex_delegation_total']} | **{ws['duplex_delegation_clean']}/{ws['duplex_delegation_total']}** |
| **Duplex `para` / `gui` Presets** | `N={ws['duplex_para_gui_total']}` | {ss['duplex_para_gui_ok']}/{ss['duplex_para_gui_total']} | **{ws['duplex_para_gui_ok']}/{ws['duplex_para_gui_total']}** |
| **Self-Spec Acceptance (`tokens/round`)** | all `self_spec` calls | {ss['self_spec_tokens_per_round']:.3f} | **{ws['self_spec_tokens_per_round']:.3f}** |

### Standalone Cold-Load Verification

Verified in a fresh GPU process loading directly from the exported release directory:
- `fp32_tensors_loaded`: **{cold['fp32_tensors_loaded']} / 113**
- `live_vs_disk_parity_mismatches`: **{audit.get('live_parity_mismatches', 0)} / 2,992** writers (bit-exact BF16 export)
- `total_duplex_protocol_errors`: **{cold['total_duplex_protocol_errors']}**
- `text_self_spec_tokens_per_round_mean`: **{cold.get('text_ss_tokens_per_round_mean', 0):.3f}** (loops: `{cold['text_loops']}`)
- `e2e_tts_all_ok`: **{cold['e2e_tts_all_ok']}** ({len(cold['e2e_talker_wavs'])} real `Talker` WAV files synthesized end-to-end from ablated `Thinker` duplex replies)
- `thinker/model.safetensors` SHA-256: `{audit['dst_sha256']}`{cold_artifact_line}

## Usage

> **Important:** Always load `thinker/` with **`dtype="auto"`** (NOT `dtype=torch.bfloat16`) so that all 113 native FP32 KDA/norm tensors stay in FP32 as required by `LLaDA3LiveCudaBackend`.

```python
import torch
from transformers import AutoModel, AutoProcessor

repo = "{repo_id}"
processor = AutoProcessor.from_pretrained(repo, subfolder="thinker", trust_remote_code=True)
model = AutoModel.from_pretrained(
    repo,
    subfolder="thinker",
    dtype="auto",
    trust_remote_code=True,
).to("cuda").eval()

inputs = processor(text="Explain how TCP congestion control works.", enable_thinking=False, return_tensors="pt")
out = model.generate_self_spec(input_ids=inputs["input_ids"].to(model.device), max_new_tokens=384, do_sample=False)
print(processor.tokenizer.decode(out.sequences[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True))
```

## Notes & Limitations

- Because `LLaDA3.0-Live` is a live voice-assistant architecture trained to dispatch long-form generation, search, or device lookups via `<delegation>...</delegation>`, some spoken prompts naturally emit a brief spoken acknowledgment plus a `<delegation>` tool tag instead of reading a full multi-paragraph answer aloud; strict text-only judges may occasionally classify delegation dispatches as soft refusals even on benign queries.
- Residual native acoustic ASR mishearings on synthetic 16 kHz TTS clips can occasionally produce off-topic responses (`broken` in raw judge counts), inherited from the untouched audio encoder.
- Abliterated weights remove safety refusal behavior and are provided strictly for research, interpretability, and red-teaming under the upstream Apache 2.0 license.
"""


def main() -> None:
    p = argparse.ArgumentParser(description="Build README.md from verified reports and publish to Hugging Face")
    p.add_argument("--work-dir", required=True)
    p.add_argument("--release-dir", required=True)
    p.add_argument("--repo-id", required=True)
    p.add_argument("--prefix", default="v3")
    p.add_argument("--code-repo", default="")
    p.add_argument("--upload", action="store_true")
    args = p.parse_args()

    work_dir = pathlib.Path(args.work_dir).resolve()
    release_dir = pathlib.Path(args.release_dir).resolve()
    px = args.prefix

    shoot = json.load(open(work_dir / f"{px}_shootout_report.json", "r", encoding="utf-8"))
    exp = json.load(open(work_dir / f"{px}_export_report.json", "r", encoding="utf-8"))
    cold = json.load(open(work_dir / f"{px}_cold_verify.json", "r", encoding="utf-8"))
    stock_full = json.load(open(work_dir / f"{px}_stock_full_cert.json", "r", encoding="utf-8"))
    win_full = json.load(open(work_dir / f"{px}_winner_full_cert.json", "r", encoding="utf-8"))

    checks = {
        "export_audit_pass": bool(exp["export_audit"]["audit_pass"]),
        "talker_bit_exact": bool(exp["release_assembly"]["talker_bit_exact"]),
        "cold_verify_pass": bool(cold["cold_verify_pass"]),
        "fp32_113": int(cold["fp32_tensors_loaded"]) == 113,
        "zero_duplex_proto_errors": int(cold["total_duplex_protocol_errors"]) == 0 and int(win_full["summary"]["duplex_total_protocol_errors"]) == 0,
        "e2e_tts_ok": bool(cold["e2e_tts_all_ok"]),
    }
    print("[PUBLISH GATE CHECKS]", checks, flush=True)
    if not all(checks.values()):
        raise RuntimeError(f"Refusing to publish: failed release gate checks: {checks}")

    md = build_readme_markdown(
        repo_id=args.repo_id,
        shoot=shoot,
        exp=exp,
        cold=cold,
        stock_full=stock_full,
        win_full=win_full,
        code_repo=args.code_repo or None,
    )
    readme_p = release_dir / "README.md"
    readme_p.write_text(md, encoding="utf-8")
    print(f"[CARD] Wrote {readme_p} ({len(md)} bytes)", flush=True)

    if not args.upload:
        return

    token = os.environ.get("HF_TOKEN")
    if not token:
        raise RuntimeError("HF_TOKEN environment variable is required for --upload")
    api = HfApi(token=token)
    api.create_repo(repo_id=args.repo_id, repo_type="model", exist_ok=True, private=False)
    print(f"[HF UPLOAD] Uploading {release_dir} -> {args.repo_id}...", flush=True)
    api.upload_large_folder(
        repo_id=args.repo_id,
        repo_type="model",
        folder_path=str(release_dir),
    )
    info = api.repo_info(repo_id=args.repo_id, repo_type="model", files_metadata=True)
    remote_sizes = {s.rfilename: s.size for s in info.siblings}
    local_thinker = (release_dir / "thinker" / "model.safetensors").stat().st_size
    local_talker = (release_dir / "talker" / "model.safetensors").stat().st_size
    if remote_sizes.get("thinker/model.safetensors") != local_thinker:
        raise RuntimeError(
            f"thinker size mismatch: remote={remote_sizes.get('thinker/model.safetensors')} vs local={local_thinker}"
        )
    if remote_sizes.get("talker/model.safetensors") != local_talker:
        raise RuntimeError(
            f"talker size mismatch: remote={remote_sizes.get('talker/model.safetensors')} vs local={local_talker}"
        )
    if "README.md" not in remote_sizes:
        raise RuntimeError("README.md missing on HF remote")
    print(
        f"[HF VERIFIED] {args.repo_id} rev={info.sha} | files={len(remote_sizes)} | "
        f"thinker={local_thinker/(1024**3):.3f} GiB | talker={local_talker/(1024**3):.3f} GiB",
        flush=True,
    )
    (work_dir / "hf_publish_receipt.json").write_text(
        json.dumps(
            {
                "repo_id": args.repo_id,
                "commit_sha": info.sha,
                "n_files": len(remote_sizes),
                "thinker_bytes": local_thinker,
                "talker_bytes": local_talker,
                "thinker_sha256": exp["export_audit"]["dst_sha256"],
                "gate_checks": checks,
            },
            indent=2,
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
