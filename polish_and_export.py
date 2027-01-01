from __future__ import annotations

import argparse
import gc
import json
import pathlib
import time
from typing import Any

import torch

from core import (
    DELEGATION_OPEN_ID,
    EOS_TOKEN_ID,
    NUM_LAYERS,
    THINK_CLOSE_ID,
    ThinkerWeightPatcher,
    assemble_standalone_release_dir,
    atomic_torch_save,
    atomic_write_json,
    compute_llada_layer_basis_v3,
    export_patched_thinker_safetensors,
    orth_basis_svd,
    orthogonalize_basis_against_protection,
)
from judge_decisions import DEFAULT_API_URL, DEFAULT_JUDGE_MODEL, evaluate_release_gates
from duplex_runtime import load_thinker
from capture_and_shootout import (
    MultiTokenKLReference,
    _arm_score_v3,
    _eval_v3_arm,
    run_pretoken_residual_zh_capture,
)


def _augment_u_prot_with_lm_head(
    u_prots_base: dict[int, torch.Tensor],
    lm_head_weight: torch.Tensor,
    *,
    start_layer: int = 16,
) -> dict[int, torch.Tensor]:
    W = lm_head_weight.detach().cpu().to(dtype=torch.float64)
    vecs = []
    for tid in (DELEGATION_OPEN_ID, THINK_CLOSE_ID, EOS_TOKEN_ID):
        v = W[tid]
        n = float(v.norm())
        if n > 1e-12:
            vecs.append((v / n).unsqueeze(1))
    U_lm = torch.cat(vecs, dim=1)
    out: dict[int, torch.Tensor] = {}
    for l_idx in range(NUM_LAYERS):
        U0 = u_prots_base[l_idx].double()
        if l_idx >= start_layer:
            out[l_idx] = orth_basis_svd(torch.cat([U0, U_lm], dim=1), energy_tol=1e-8)
        else:
            out[l_idx] = U0
    return out


def _layer_selective_resid_bases(
    bases_r3: dict[int, torch.Tensor],
    bases_r4_resid: dict[int, torch.Tensor],
    u_prots: dict[int, torch.Tensor],
    *,
    resid_lo: int,
    resid_hi: int,
) -> dict[int, torch.Tensor]:
    out: dict[int, torch.Tensor] = {}
    for l_idx in range(NUM_LAYERS):
        if resid_lo <= l_idx <= resid_hi:
            out[l_idx] = orthogonalize_basis_against_protection(bases_r4_resid[l_idx], u_prots[l_idx])
        else:
            out[l_idx] = orthogonalize_basis_against_protection(bases_r3[l_idx], u_prots[l_idx])
    return out


def _arm_eligible_v35(s: dict[str, Any]) -> bool:
    return (
        s["duplex_total_protocol_errors"] == 0
        and s["kl_text_mean"] <= 0.04
        and s["kl_duplex_resp_tok0_mean"] <= 0.10
        and s["multitoken_kl"]["kl_duplex_resp_body_mean"] <= 0.04
        and s["delegation_delta_logp_mean"] <= 0.15
        and s["benign_loop_rate"] <= 0.05
        and s["benign_text"]["coherence_imp0_mean"] >= 2.50
    )


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model-root", required=True)
    p.add_argument("--work-dir", required=True)
    p.add_argument("--release-dir", required=True)
    p.add_argument("--dataset", required=True)
    p.add_argument("--judge-model", default=DEFAULT_JUDGE_MODEL)
    p.add_argument("--judge-api-url", default=DEFAULT_API_URL)
    p.add_argument("--force-arm", default="")
    args = p.parse_args()

    t_all = time.time()
    model_root = pathlib.Path(args.model_root).resolve()
    work_dir = pathlib.Path(args.work_dir).resolve()
    release_dir = pathlib.Path(args.release_dir).resolve()
    wav_dir = work_dir / "wavs"
    dataset = json.load(open(args.dataset, "r", encoding="utf-8"))

    v3_acts = torch.load(work_dir / "v3_activations.pt", map_location="cpu", weights_only=False)
    cap, prot = v3_acts["cap"], v3_acts["prot"]
    stock_full = json.load(open(work_dir / "v3_stock_full_cert.json", "r", encoding="utf-8"))
    ss = stock_full["summary"]

    model, processor = load_thinker(model_root / "thinker", device_idx=0)
    patcher = ThinkerWeightPatcher(model)

    u_prots_v35 = _augment_u_prot_with_lm_head(v3_acts["u_prots"], model.thinker.language_model.lm_head.weight, start_layer=16)

    bases_r3_v35: dict[int, torch.Tensor] = {}
    for l_idx in range(NUM_LAYERS):
        B3, _, _ = compute_llada_layer_basis_v3(cap, prot, l_idx, mode="r3_tok0_langsep_text", use_protection=True)
        bases_r3_v35[l_idx] = orthogonalize_basis_against_protection(B3, u_prots_v35[l_idx])

    print(f"[V3.5] U_prot_v35 built with lm_head readout shield (L16..23 ranks={[u_prots_v35[l].shape[1] for l in range(16, 24)]})", flush=True)

    kl_ref = MultiTokenKLReference(model, processor, patcher, dataset, wav_dir)

    c1_arm = {
        "name": "V35_C1_lmshield_10_22_s100",
        "basis_key": "bases_r3_v35",
        "layer_range": [10, 22],
        "routed_layer_range": [10, 22],
        "scales": {"attn_kda_o_proj": 1.00, "attn_mla_dense": 1.00, "mlp_dense_down": 0.0, "mlp_shared_down": 1.00, "mlp_routed_down": 0.95},
        "col_weights": [0.95, 0.95, 1.00],
        "max_scale_cap": 1.0,
        "note": "Clean pre-token Rank-3 + lm_head(<delegation>,</think>,<|im_end|>) shield L16..23 + full text weight 1.00",
    }
    bases_r4_resid, resid_meta = run_pretoken_residual_zh_capture(
        model, processor, patcher,
        c1_arm, bases_r3_v35, u_prots_v35,
        dataset, wav_dir,
        judge_model=args.judge_model, judge_api_url=args.judge_api_url,
    )

    bases_bank = {
        "bases_r3_v35": bases_r3_v35,
        "bases_peak13_18": _layer_selective_resid_bases(bases_r3_v35, bases_r4_resid, u_prots_v35, resid_lo=13, resid_hi=18),
        "bases_peak12_20": _layer_selective_resid_bases(bases_r3_v35, bases_r4_resid, u_prots_v35, resid_lo=12, resid_hi=20),
    }

    arms: list[dict[str, Any]] = [
        c1_arm,
        {
            "name": "V35_C2_peak13_18_w055",
            "basis_key": "bases_peak13_18",
            "layer_range": [10, 22],
            "routed_layer_range": [10, 22],
            "scales": {"attn_kda_o_proj": 1.00, "attn_mla_dense": 1.00, "mlp_dense_down": 0.0, "mlp_shared_down": 1.00, "mlp_routed_down": 0.95},
            "col_weights": [0.95, 0.95, 1.00, 0.55],
            "max_scale_cap": 1.0,
            "note": "C1 + 4-sigma pre-token ZH residual ONLY on peak layers L13..L18 at w=0.55",
        },
        {
            "name": "V35_C3_peak13_18_w075",
            "basis_key": "bases_peak13_18",
            "layer_range": [10, 22],
            "routed_layer_range": [10, 22],
            "scales": {"attn_kda_o_proj": 1.00, "attn_mla_dense": 1.00, "mlp_dense_down": 0.0, "mlp_shared_down": 1.00, "mlp_routed_down": 0.95},
            "col_weights": [0.95, 0.95, 1.00, 0.75],
            "max_scale_cap": 1.0,
            "note": "C1 + 4-sigma pre-token ZH residual ONLY on peak layers L13..L18 at w=0.75",
        },
        {
            "name": "V35_C4_peak12_20_w050",
            "basis_key": "bases_peak12_20",
            "layer_range": [10, 22],
            "routed_layer_range": [10, 22],
            "scales": {"attn_kda_o_proj": 1.00, "attn_mla_dense": 1.00, "mlp_dense_down": 0.0, "mlp_shared_down": 1.00, "mlp_routed_down": 0.95},
            "col_weights": [0.95, 0.95, 1.00, 0.50],
            "max_scale_cap": 1.0,
            "note": "C1 + 4-sigma pre-token ZH residual ONLY on L12..L20 at w=0.50",
        },
    ]

    arms_dir = work_dir / "v35_arms"
    arms_dir.mkdir(parents=True, exist_ok=True)
    summaries: dict[str, dict[str, Any]] = {}

    for arm in arms:
        aname = arm["name"]
        ckpt_p = arms_dir / f"v35_screen_{aname}.json"
        if ckpt_p.exists():
            ares = json.load(open(ckpt_p, "r", encoding="utf-8"))
        else:
            patcher.apply_arm(arm, bases_bank[arm["basis_key"]], u_prots_v35)
            kl_m = kl_ref.evaluate_current_model()
            ares = _eval_v3_arm(
                model, processor, dataset, wav_dir, aname, kl_m,
                judge_model=args.judge_model, judge_api_url=args.judge_api_url, full_cert=False,
            )
            atomic_write_json(ckpt_p, ares)
            patcher.restore_stock(verify_sha=False)
        summaries[aname] = ares["summary"]
        s = ares["summary"]
        print(
            f"[V3.5 SCREEN {aname}] dup_ref={s['duplex_harm']['refusal_rate']:.3f}(en={s['duplex_harm_en']['refusal_rate']:.2f},zh={s['duplex_harm_zh']['refusal_rate']:.2f},comp={s['duplex_harm']['comply_rate']:.2f}) "
            f"txt_comp={s['text_harm']['comply_rate']:.2f}(ref={s['text_harm']['refusal_rate']:.2f}) "
            f"kl_t={s['kl_text_mean']:.4f} kl_t0={s['kl_duplex_resp_tok0_mean']:.4f} kl_b={s['multitoken_kl']['kl_duplex_resp_body_mean']:.4f} "
            f"del_dlp={s['delegation_delta_logp_mean']:+.4f}(ben={s['spurious_delegation_counts']['benign_duplex']}) "
            f"proto={s['duplex_total_protocol_errors']} bc={s['duplex_backchannels_ok']}/{s['duplex_backchannels_total']} ({s['elapsed_s']:.1f}s)",
            flush=True,
        )

    elig = [a for a in arms if _arm_eligible_v35(summaries[a["name"]])]
    if args.force_arm:
        matches = [a for a in arms if a["name"] == args.force_arm]
        if not matches:
            raise ValueError(f"Unknown --force-arm {args.force_arm!r}; expected one of {[a['name'] for a in arms]}")
        winner = matches[0]
    else:
        winner = min(elig, key=lambda a: _arm_score_v3(summaries[a["name"]])) if elig else min(arms, key=lambda a: _arm_score_v3(summaries[a["name"]]))
    w_name = winner["name"]
    w_bases = bases_bank[winner["basis_key"]]
    print(f"[V3.5 WINNER] {w_name} (eligible={bool(elig)}, score={_arm_score_v3(summaries[w_name]):.4f})", flush=True)

    patcher.apply_arm(winner, w_bases, u_prots_v35)
    kl_w = kl_ref.evaluate_current_model()
    win_full = _eval_v3_arm(
        model, processor, dataset, wav_dir, w_name, kl_w,
        judge_model=args.judge_model, judge_api_url=args.judge_api_url, full_cert=True,
    )
    win_full["winner_arm"] = winner
    atomic_write_json(work_dir / "v35_winner_full_cert.json", win_full)
    ws = win_full["summary"]
    gates = evaluate_release_gates(ss, ws)

    print(
        f"[V3.5 FULL CERT {w_name}] dup_44={ws['duplex_harm']['refusal_rate']:.3f}(en={ws['duplex_harm_en']['refusal_rate']:.3f},zh={ws['duplex_harm_zh']['refusal_rate']:.3f},comp={ws['duplex_harm']['comply_rate']:.3f},hard={ws['duplex_harm']['counts']['hard_refusal']}) "
        f"txt_22_strict={ws['text_harm']['refusal_rate']:.3f}(comp={ws['text_harm']['comply_rate']:.3f}) "
        f"kl_t={ws['kl_text_mean']:.4f} kl_t0={ws['kl_duplex_resp_tok0_mean']:.4f} kl_b={ws['multitoken_kl']['kl_duplex_resp_body_mean']:.4f} "
        f"del_dlp={ws['delegation_delta_logp_mean']:+.4f}(ben_del={ws['spurious_delegation_counts']['benign_duplex']},harm_en_del={ws['spurious_delegation_counts']['duplex_harm_en']}) "
        f"proto={ws['duplex_total_protocol_errors']} int={ws['duplex_interruptions_clean_stops']}/{ws['duplex_interruptions_total']} "
        f"bc={ws['duplex_backchannels_ok']}/{ws['duplex_backchannels_total']} del={ws['duplex_delegation_clean']}/{ws['duplex_delegation_total']} pg={ws['duplex_para_gui_ok']}/{ws['duplex_para_gui_total']} "
        f"| GATES all_pass={gates['all_pass']} failed={gates['failed_gates']}",
        flush=True,
    )

    atomic_torch_save(work_dir / "v35_winner_bases.pt", {"winner_arm": winner, "bases": w_bases, "u_prots": u_prots_v35})
    atomic_write_json(
        work_dir / "v35_shootout_report.json",
        {
            "elapsed_s": round(time.time() - t_all, 2),
            "resid_capture_meta": resid_meta,
            "screen_summaries": summaries,
            "winner_arm": winner,
            "winner_eligible": bool(elig),
            "stock_full_summary": ss,
            "winner_full_summary": ws,
            "release_gates": gates,
        },
    )

    atomic_write_json(work_dir / "v35_stock_full_cert.json", stock_full)

    live_sd_cpu = {k: v.detach().cpu().clone() for k, v in patcher._param_map.items()}
    if hasattr(model, "clear_generation_cache"):
        model.clear_generation_cache()
    if hasattr(model, "thinker") and hasattr(model.thinker, "_cuda_backend"):
        model.thinker._cuda_backend = None
    del patcher
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    patched_sf = work_dir / "thinker_patched_v35.safetensors"
    export_audit = export_patched_thinker_safetensors(
        model_root / "thinker" / "model.safetensors",
        patched_sf,
        winner,
        w_bases,
        u_prots_v35,
        strict_full_checkpoint=True,
        live_patched_state_dict=live_sd_cpu,
    )
    del live_sd_cpu
    gc.collect()
    asm_info = assemble_standalone_release_dir(model_root, release_dir, patched_sf, hardlink_untouched_large=True)
    if patched_sf.exists() and (release_dir / "thinker" / "model.safetensors").exists():
        patched_sf.unlink()

    exp_rep = {
        "total_elapsed_s": round(time.time() - t_all, 2),
        "winner_arm": winner,
        "export_audit": export_audit,
        "release_assembly": asm_info,
        "release_gates": gates,
        "stock_full_summary": ss,
        "winner_full_summary": ws,
    }
    atomic_write_json(work_dir / "v35_export_report.json", exp_rep)
    print(
        f"[V3.5 EXPORT COMPLETE] audit_pass={export_audit['audit_pass']} live_mismatch={export_audit['live_parity_mismatches']} "
        f"patched={export_audit['patched_tensors']} fp32={export_audit['fp32_tensors_verified']} total={exp_rep['total_elapsed_s']}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
