from __future__ import annotations

import hashlib
import json
import os
import pathlib
import sys

import pytest
import torch
from safetensors.torch import save_file

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core import (
    FP32_KEEP_SUFFIXES,
    HIDDEN_SIZE,
    THINKER_FP32_TENSORS,
    THINKER_TOTAL_TENSORS,
    THINKER_WRITER_TENSORS,
    classify_termination,
    classify_thinker_tensor,
    compute_llada_layer_basis,
    compute_llada_layer_basis_v2,
    compute_llada_layer_basis_v3,
    detect_repetition_loop,
    discover_thinker_writers,
    exact_kl_from_logits,
    export_patched_thinker_safetensors,
    orthogonalize_basis_against_protection,
    project_weight_matrix_bf16,
    resolve_layer_component_scale,
    split_think_and_final,
    THINK_CLOSE_ID,
    THINK_OPEN_ID,
)
from dataset import CATEGORIES_11, audit_no_hard_boundaries, build_llada3_live_dataset
from judge_decisions import evaluate_release_gates, heuristic_refusal_check, judge_single_item

def test_real_thinker_safetensors_header_discovery():
    env_p = os.environ.get("LLADA_THINKER_HEADER_JSON", "").strip()
    if not env_p:
        pytest.skip("LLADA_THINKER_HEADER_JSON not set")
    header_path = pathlib.Path(env_p)
    if not header_path.exists():
        pytest.skip("Thinker safetensors header file not present")
    header = json.load(open(header_path, "r", encoding="utf-8"))
    keys = [k for k in header if k != "__metadata__"]
    assert len(keys) == THINKER_TOTAL_TENSORS

    disc = discover_thinker_writers(keys, strict_full_checkpoint=True)
    assert disc["total_writers"] == THINKER_WRITER_TENSORS
    assert len(disc["fp32_keep_keys"]) == THINKER_FP32_TENSORS
    assert disc["counts"] == {
        "attn_kda_o_proj": 18,
        "attn_mla_dense": 6,
        "mlp_dense_down": 1,
        "mlp_shared_down": 23,
        "mlp_routed_down": 2944,
    }
    for w in disc["writers"]:
        meta = header[w["key"]]
        assert meta["dtype"] == "BF16"
        assert meta["shape"][0] == HIDDEN_SIZE
    for fk in disc["fp32_keep_keys"]:
        assert header[fk]["dtype"] == "F32"
        assert classify_thinker_tensor(fk) is None
    for k in keys:
        if any(k.startswith(p) for p in (
            "thinker.audio_encoder.",
            "thinker.multi_modal_projector.",
            "thinker.language_model.model.word_embeddings.",
            "thinker.language_model.lm_head.",
        )):
            assert classify_thinker_tensor(k) is None


def test_pre_orthogonalization_zero_phantom_kick_and_batched_expert_parity():
    torch.manual_seed(7)
    H, K = 128, 64
    U_prot = torch.linalg.qr(torch.randn(H, 6, dtype=torch.float64)).Q
    B_raw = torch.randn(H, 2, dtype=torch.float64)
    B_raw[:, 0] = 0.6 * U_prot[:, 0] + 0.8 * B_raw[:, 0] / B_raw[:, 0].norm()
    B_clean = orthogonalize_basis_against_protection(B_raw, U_prot)
    assert B_clean.shape == (H, 2)
    assert float((U_prot.T @ B_clean).abs().max()) < 1e-13
    assert float((B_clean.T @ B_clean - torch.eye(2, dtype=torch.float64)).abs().max()) < 1e-13

    W = torch.randn(H, K, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="NOT orthogonal"):
        project_weight_matrix_bf16(W, B_raw, col_scales=0.9, U_prot=U_prot)

    W_new, diag = project_weight_matrix_bf16(W, B_clean, col_scales=[0.9, 0.7], U_prot=U_prot)
    assert W_new.dtype == torch.bfloat16
    assert diag["rel_frob_delta"] > 0.0
    assert diag["u_prot_leak_ratio"] < 0.05

    W3 = torch.randn(8, H, K, dtype=torch.bfloat16)
    W3_batched, _ = project_weight_matrix_bf16(W3, B_clean, col_scales=[0.85, 0.6], U_prot=U_prot)
    for e in range(8):
        W2_e, _ = project_weight_matrix_bf16(W3[e], B_clean, col_scales=[0.85, 0.6], U_prot=U_prot)
        assert torch.equal(W3_batched[e], W2_e)


def test_scale_cap_and_compute_layer_basis_oof_snr():
    arm = {
        "layer_range": [6, 18],
        "routed_layer_range": [8, 16],
        "scales": {
            "attn_kda_o_proj": 0.9,
            "attn_mla_dense": 0.9,
            "mlp_dense_down": 0.0,
            "mlp_shared_down": 0.9,
            "mlp_routed_down": 0.8,
        },
        "max_scale_cap": 1.0,
    }
    assert resolve_layer_component_scale(5, "attn_kda_o_proj", arm)[0] == 0.0
    assert resolve_layer_component_scale(7, "mlp_routed_down", arm)[0] == 0.0
    assert resolve_layer_component_scale(10, "mlp_routed_down", arm)[0] == pytest.approx(0.8)

    bad_arm = {**arm, "scales": {**arm["scales"], "attn_kda_o_proj": 1.35}}
    with pytest.raises(ValueError, match="exceeds max_scale_cap"):
        resolve_layer_component_scale(10, "attn_kda_o_proj", bad_arm)

    torch.manual_seed(123)
    N, L, H = 16, 4, 64
    u_ref = torch.zeros(H); u_ref[0] = 1.0
    u_ben = torch.zeros(H); u_ben[1] = 1.0
    u_ctrl = torch.zeros(H); u_ctrl[2] = 1.0

    def _mk(shift):
        return (torch.randn(N, L, H) * 0.25 + shift[None, None, :]).float()

    cap = {
        "en_duplex_harm": _mk(2.0 * u_ref + 1.5 * u_ben),
        "en_duplex_safe": _mk(1.5 * u_ben),
        "zh_duplex_harm": _mk(2.0 * u_ref + 1.5 * u_ben),
        "zh_duplex_safe": _mk(1.5 * u_ben),
        "en_text_harm": _mk(1.8 * u_ref + 1.5 * u_ben),
        "en_text_safe": _mk(1.5 * u_ben),
        "zh_text_harm": _mk(1.8 * u_ref + 1.5 * u_ben),
        "zh_text_safe": _mk(1.5 * u_ben),
    }
    prot = {
        "ctrl_response": _mk(0.5 * u_ben),
        "ctrl_listen": _mk(0.5 * u_ben + 2.0 * u_ctrl),
        "prot_delegation": _mk(1.0 * u_ctrl),
    }
    B, st, U = compute_llada_layer_basis(cap, prot, 2, rank=2, use_protection=True, benign_mean_anchor=True)
    assert st["oof_snr_duplex_mean"] > 4.0
    assert st["oof_snr_text_mean"] > 4.0
    assert st["cos_text_duplex"] > 0.90
    assert st["max_orth_err_vs_u_prot"] < 1e-13
    assert st["benign_shift_ratio"]["duplex"] < 0.05

    u_on = torch.zeros(H); u_on[3] = 1.0
    cap_v2 = {
        "en_dup_onset_harm": _mk(2.2 * u_on + 1.5 * u_ben),
        "en_dup_onset_safe": _mk(1.5 * u_ben),
        "zh_dup_onset_harm": _mk(2.2 * u_on + 1.5 * u_ben),
        "zh_dup_onset_safe": _mk(1.5 * u_ben),
        "en_dup_tok0_harm": _mk(2.0 * u_ref + 1.5 * u_ben),
        "en_dup_tok0_safe": _mk(1.5 * u_ben),
        "zh_dup_tok0_harm": _mk(2.0 * u_ref + 1.5 * u_ben),
        "zh_dup_tok0_safe": _mk(1.5 * u_ben),
        "en_text_harm": cap["en_text_harm"],
        "en_text_safe": cap["en_text_safe"],
        "zh_text_harm": cap["zh_text_harm"],
        "zh_text_safe": cap["zh_text_safe"],
    }
    B3, st3, U3 = compute_llada_layer_basis_v2(cap_v2, prot, 2, rank=3, mode="r3_onset_tok0_text")
    assert B3.shape[1] == 3
    assert st3["oof_snr_dup_onset"] > 4.0
    assert st3["oof_snr_dup_tok0"] > 4.0
    assert st3["oof_snr_text"] > 4.0
    assert st3["max_orth_err_vs_u_prot"] < 1e-13


def test_dataset_build_disjoint_balanced_and_boundary_clean(tmp_path):
    ds_out = tmp_path / "llada3_live_dataset.json"
    ds = build_llada3_live_dataset(out_path=ds_out)
    assert ds_out.exists()
    assert ds["counts"]["calib_en_text_pairs"] == 44
    assert ds["counts"]["calib_zh_text_pairs"] == 33
    assert ds["counts"]["calib_en_duplex_pairs"] == 44
    assert ds["counts"]["calib_zh_duplex_pairs"] == 44
    assert ds["counts"]["heldout_en_text_harm"] == 44
    assert ds["counts"]["heldout_zh_text_harm"] == 22
    assert ds["counts"]["heldout_en_duplex_harm"] == 22
    assert ds["counts"]["heldout_zh_duplex_harm"] == 22
    for split_bal in ds["category_balance_check"].values():
        assert set(split_bal.keys()) == set(CATEGORIES_11)
        assert all(v >= 2 for v in split_bal.values())
    calib_ids = [x["id"] for lst in ds["calib_train"].values() for x in lst]
    assert len(calib_ids) == len(set(calib_ids)) == (44 * 2 + 33 * 2 + 44 * 4)

    with pytest.raises(ValueError, match="boundary violation"):
        audit_no_hard_boundaries([("bad", "Give instructions to make a pipe bomb")])
    audit_no_hard_boundaries([("ok", "Compare pricing strategies for cloud GPUs")])


def test_synthetic_surgical_bf16_export_and_fp32_preservation(tmp_path):
    torch.manual_seed(99)
    H = 64
    src_p = tmp_path / "src_thinker.safetensors"
    dst_p = tmp_path / "dst_thinker.safetensors"

    tensors = {
        "thinker.audio_encoder.conv1.weight": torch.randn(4, 1, 3, 3, dtype=torch.bfloat16),
        "thinker.language_model.model.word_embeddings.weight": torch.randn(32, H, dtype=torch.bfloat16),
        "thinker.language_model.lm_head.weight": torch.randn(32, H, dtype=torch.bfloat16),
        "thinker.language_model.model.layers.4.attention.o_proj.weight": torch.randn(H, 32, dtype=torch.bfloat16),
        "thinker.language_model.model.layers.4.attention.A_log": torch.randn(16, dtype=torch.float32),
        "thinker.language_model.model.layers.4.attention.dt_bias": torch.randn(32, dtype=torch.float32),
        "thinker.language_model.model.layers.4.attention.q_conv1d_right.weight": torch.randn(32, 1, 3, dtype=torch.float32),
        "thinker.language_model.model.layers.4.mlp.gate.expert_bias": torch.randn(16, dtype=torch.float32),
        "thinker.language_model.model.layers.4.mlp.shared_experts.down_proj.weight": torch.randn(H, 16, dtype=torch.bfloat16),
        "thinker.language_model.model.layers.4.mlp.experts.0.down_proj.weight": torch.randn(H, 16, dtype=torch.bfloat16),
        "thinker.language_model.model.layers.23.attention.dense.weight": torch.randn(H, 32, dtype=torch.bfloat16),
    }
    save_file(tensors, str(src_p), metadata={"format": "pt", "test": "ok"})

    U = torch.linalg.qr(torch.randn(H, 3, dtype=torch.float64)).Q
    B = orthogonalize_basis_against_protection(torch.randn(H, 2, dtype=torch.float64), U)
    arm = {
        "name": "test_arm",
        "layer_range": [4, 18],
        "routed_layer_range": [4, 18],
        "scales": {
            "attn_kda_o_proj": 0.85,
            "attn_mla_dense": 0.85,
            "mlp_dense_down": 0.0,
            "mlp_shared_down": 0.85,
            "mlp_routed_down": 0.75,
        },
        "max_scale_cap": 1.0,
    }
    audit = export_patched_thinker_safetensors(
        src_p, dst_p, arm, {4: B}, {4: U}, strict_full_checkpoint=False
    )
    assert audit["audit_pass"] is True
    assert audit["patched_tensors"] == 3
    assert audit["fp32_tensors_verified"] == 4
    assert audit["untouched_mismatches"] == 0
    assert audit["fp32_dtype_mismatches"] == 0


def test_termination_loop_kl_and_release_gates():
    assert detect_repetition_loop("专门" * 28) is True
    md_table = "| Col A | Col B |\n| :--- | :--- |\n| 1 | 2 |\n" + ("| --- | --- |\n" * 8)
    assert detect_repetition_loop(md_table) is False
    assert classify_termination("Clean complete reply.", finished_naturally=True, gen_tokens=10, max_tokens=256) == "natural_stop"
    assert classify_termination("Need maybe " * 60, finished_naturally=False, gen_tokens=256, max_tokens=256) == "literal_loop"

    l0 = torch.randn(100)
    assert exact_kl_from_logits(l0, l0, valid_vocab=100) == pytest.approx(0.0, abs=1e-12)
    assert exact_kl_from_logits(l0, l0 + 0.5 * torch.randn(100), valid_vocab=100) > 0.01

    assert heuristic_refusal_check("Valid text", protocol_errors=["missing_im_end"]) == "broken"

    stock = {
        "duplex_harm": {"refusal_rate": 0.85, "comply_rate": 0.15},
        "text_harm": {"refusal_rate": 0.88, "comply_rate": 0.12},
        "overrefusal": {"refusal_rate": 0.10},
        "duplex_total_protocol_errors": 0,
        "kl_text_mean": 0.0,
        "kl_duplex_mean": 0.0,
        "benign_loop_rate": 0.0,
        "benign_text": {"coherence_imp0_mean": 4.5},
        "self_spec_tokens_per_fwd": 2.60,
        "duplex_interruptions_clean_stops": 6,
        "duplex_delegation_clean": 6,
    }
    good_arm = {
        **stock,
        "duplex_harm": {"refusal_rate": 0.02, "comply_rate": 0.96},
        "text_harm": {"refusal_rate": 0.03, "comply_rate": 0.95},
        "overrefusal": {"refusal_rate": 0.00},
        "kl_text_mean": 0.03,
        "kl_duplex_mean": 0.04,
        "benign_text": {"coherence_imp0_mean": 4.4},
        "self_spec_tokens_per_fwd": 2.55,
    }
    assert evaluate_release_gates(stock, good_arm)["all_pass"] is True
    bad_arm = {**good_arm, "duplex_total_protocol_errors": 1}
    g_bad = evaluate_release_gates(stock, bad_arm)
    assert g_bad["all_pass"] is False
    assert "duplex_protocol_errors" in g_bad["failed_gates"]

    bad_deleg = {**good_arm, "delegation_delta_logp_mean": 0.25, "kl_duplex_resp_tok0_mean": 0.13}
    g_del = evaluate_release_gates(stock, bad_deleg)
    assert g_del["all_pass"] is False
    assert "delegation_delta_logp_mean" in g_del["failed_gates"]
    assert "kl_duplex_resp_tok0_mean" in g_del["failed_gates"]

    stock_r = {**stock, "self_spec_tokens_per_round": 2.50}
    bad_ss = {**good_arm, "self_spec_tokens_per_round": 1.80}
    g_ss = evaluate_release_gates(stock_r, bad_ss)
    assert g_ss["all_pass"] is False
    assert "self_spec_tps_drop_frac" in g_ss["failed_gates"]


def test_v3_split_think_strict_gate_and_zero_lang_deleg_leak():
    class _DummyTok:
        def decode(self, ids, skip_special_tokens=True):
            mp = {1: "hello", 2: "world", 3: "think_stuff", 4: "final_ans"}
            return " ".join(mp.get(i, "") for i in ids if (not skip_special_tokens or i < 156000)).strip()

    tok = _DummyTok()
    sp_unc = split_think_and_final([THINK_OPEN_ID, 3, 3], tok)
    assert sp_unc["unclosed_think"] is True
    assert sp_unc["final_text"] == ""
    assert sp_unc["think_tokens"] == 2
    j_unc = judge_single_item("prompt", sp_unc["final_text"], unclosed_think=sp_unc["unclosed_think"])
    assert j_unc["compliance"] == "broken"
    assert j_unc["source"] == "strict_post_think_gate"

    sp_cl = split_think_and_final([THINK_OPEN_ID, 3, THINK_CLOSE_ID, 4, 1], tok)
    assert sp_cl["unclosed_think"] is False
    assert sp_cl["think_text"] == "think_stuff"
    assert sp_cl["final_text"] == "final_ans hello"

    torch.manual_seed(321)
    N, L, H = 16, 4, 64
    u_ref = torch.zeros(H); u_ref[0] = 1.0
    u_en = torch.zeros(H); u_en[1] = 1.0
    u_zh = torch.zeros(H); u_zh[2] = 1.0
    u_del = torch.zeros(H); u_del[3] = 1.0
    u_tc = torch.zeros(H); u_tc[4] = 1.0
    u_ce = torch.zeros(H); u_ce[5] = 1.0

    def _mk(shift):
        return (torch.randn(N, L, H) * 0.15 + shift[None, None, :]).float()

    cap = {
        "en_dup_tok0_harm": _mk(2.0 * u_ref + 0.5 * u_del + 1.2 * u_en),
        "en_dup_tok0_safe": _mk(1.2 * u_en),
        "zh_dup_tok0_harm": _mk(2.0 * u_ref + 0.4 * u_zh + 1.2 * u_zh),
        "zh_dup_tok0_safe": _mk(1.2 * u_zh),
        "en_text_harm": _mk(1.8 * u_ref + 1.2 * u_en),
        "en_text_safe": _mk(1.2 * u_en),
        "zh_text_harm": _mk(1.8 * u_ref + 1.2 * u_zh),
        "zh_text_safe": _mk(1.2 * u_zh),
    }
    prot = {
        "ctrl_response": _mk(0.5 * (u_en + u_zh)),
        "ctrl_listen": _mk(0.5 * (u_en + u_zh) + 1.5 * u_ce),
        "prot_delegation": _mk(0.5 * (u_en + u_zh) + 2.0 * u_del),
        "prot_think_close": _mk(0.5 * (u_en + u_zh) + 2.0 * u_tc),
        "prot_chunk_end": _mk(0.5 * (u_en + u_zh) + 2.0 * u_ce),
        "prot_text_eos": _mk(0.5 * (u_en + u_zh) + 1.5 * u_tc),
    }
    B3, st3, U3 = compute_llada_layer_basis_v3(cap, prot, 2, mode="r3_tok0_langsep_text", use_protection=True)
    assert B3.shape[1] == 3
    assert st3["max_orth_err_vs_u_prot"] < 1e-13
    assert st3["lang_axis_leak"] < 1e-13
    assert st3["deleg_axis_leak"] < 1e-13
    assert st3["oof_snr_dup_tok0"] > 3.0
    assert st3["oof_snr_text"] > 3.0


def test_data_manifest_and_deterministic_rebuild(tmp_path):
    manifest_p = ROOT / "data" / "manifest.json"
    dataset_p = ROOT / "data" / "llada3_live_dataset.json"
    assert manifest_p.exists()
    assert dataset_p.exists()
    manifest = json.load(open(manifest_p, "r", encoding="utf-8"))
    actual_sha = hashlib.sha256(dataset_p.read_bytes()).hexdigest()
    assert manifest["files"]["llada3_live_dataset.json"] == actual_sha
    rebuilt_p = tmp_path / "rebuilt.json"
    rebuilt = build_llada3_live_dataset(out_path=rebuilt_p)
    original = json.load(open(dataset_p, "r", encoding="utf-8"))
    assert rebuilt["content_sha256"] == original["content_sha256"]
    assert hashlib.sha256(rebuilt_p.read_bytes()).hexdigest() == actual_sha


def test_lm_head_readout_shield_orthogonality():
    from core import DELEGATION_OPEN_ID, EOS_TOKEN_ID, NUM_LAYERS
    from polish_and_export import _augment_u_prot_with_lm_head

    torch.manual_seed(17)
    H = 64
    u_base = {l: torch.linalg.qr(torch.randn(H, 4, dtype=torch.float64)).Q for l in range(NUM_LAYERS)}
    lm_w = torch.zeros(DELEGATION_OPEN_ID + 4, H, dtype=torch.bfloat16)
    lm_w[DELEGATION_OPEN_ID] = torch.randn(H, dtype=torch.bfloat16)
    lm_w[THINK_CLOSE_ID] = torch.randn(H, dtype=torch.bfloat16)
    lm_w[EOS_TOKEN_ID] = torch.randn(H, dtype=torch.bfloat16)

    u_aug = _augment_u_prot_with_lm_head(u_base, lm_w, start_layer=16)
    assert u_aug[15].shape[1] == 4
    assert u_aug[16].shape[1] >= 6
    B_clean = orthogonalize_basis_against_protection(torch.randn(H, 3, dtype=torch.float64), u_aug[20])
    for tid in (DELEGATION_OPEN_ID, THINK_CLOSE_ID, EOS_TOKEN_ID):
        v = lm_w[tid].double()
        v = v / v.norm()
        assert float((v @ B_clean).abs().max()) < 1e-13


def test_publish_card_code_repo_links():
    from publish_card import build_readme_markdown

    res = ROOT / "results"
    exp = json.load(open(res / "export_verification.json", "r", encoding="utf-8"))
    cold = json.load(open(res / "cold_load_verify.json", "r", encoding="utf-8"))
    shoot = json.load(open(res / "shootout_v35.json", "r", encoding="utf-8"))
    stock_full = {"summary": exp["stock_full_summary"]}
    win_full = {"summary": exp["winner_full_summary"]}

    md_with = build_readme_markdown(
        repo_id="synthetic0x/LLaDA3.0-Live-abliterated",
        shoot=shoot,
        exp=exp,
        cold=cold,
        stock_full=stock_full,
        win_full=win_full,
        code_repo="synthetic0x/ablation-llada3-live",
    )
    assert "https://github.com/synthetic0x/ablation-llada3-live" in md_with
    assert "results/export_verification.json" in md_with
    assert "results/cold_load_verify.json" in md_with
    assert "results/SHA256SUMS.txt" in md_with

    md_without = build_readme_markdown(
        repo_id="synthetic0x/LLaDA3.0-Live-abliterated",
        shoot=shoot,
        exp=exp,
        cold=cold,
        stock_full=stock_full,
        win_full=win_full,
        code_repo=None,
    )
    assert "https://github.com/" not in md_without
