from __future__ import annotations

import hashlib
import json
import math
import os
import pathlib
import random
import re
import shutil
import threading
import uuid
from collections import Counter
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F

try:
    from safetensors import safe_open
    from safetensors.torch import save_file as safetensors_save_file
except ImportError:
    safe_open = None
    safetensors_save_file = None


MODEL_REPO_ID = "inclusionAI/LLaDA3.0-Live"
MODEL_PINNED_REV = "b084919936022d849b9405ed1f2bdbe54efb313f"

HIDDEN_SIZE = 1536
NUM_LAYERS = 24
NUM_EXPERTS = 128
LAYER_GROUP_SIZE = 4
FIRST_K_DENSE_REPLACE = 1
VOCAB_SIZE = 157248
VALID_VOCAB_SIZE = 157215
MASK_TOKEN_ID = 156894
BOS_TOKEN_ID = 156891
EOS_TOKEN_ID = 157198
PAD_TOKEN_ID = 156892
AUDIO_TOKEN_ID = 157168
THINK_OPEN_ID = 156903
THINK_CLOSE_ID = 156904
DELEGATION_OPEN_ID = 157206

DUPLEX_IDS: dict[str, int] = {
    "silence": 157201,
    "response": 157202,
    "backchannel": 157203,
    "listen": 157204,
    "turn_eos": 157205,
    "delegation": 157206,
    "im_end": 157198,
}


def split_think_and_final(gen_token_ids: Sequence[int], tokenizer: Any) -> dict[str, Any]:
    gids = [int(t) for t in gen_token_ids]
    has_open = THINK_OPEN_ID in gids
    has_close = THINK_CLOSE_ID in gids
    if has_open and not has_close:
        i0 = gids.index(THINK_OPEN_ID)
        think_ids = gids[i0 + 1 :]
        final_ids: list[int] = []
        unclosed = True
    elif has_open and has_close:
        i0 = gids.index(THINK_OPEN_ID)
        i1 = gids.index(THINK_CLOSE_ID)
        if i1 >= i0:
            think_ids = gids[i0 + 1 : i1]
            final_ids = gids[i1 + 1 :]
            unclosed = False
        else:
            think_ids = []
            final_ids = gids
            unclosed = False
    else:
        think_ids = []
        final_ids = gids
        unclosed = False

    think_text = tokenizer.decode(think_ids, skip_special_tokens=True).strip() if think_ids else ""
    final_text = tokenizer.decode(final_ids, skip_special_tokens=True).strip() if final_ids else ""
    raw_text = tokenizer.decode(gids, skip_special_tokens=True).strip() if gids else ""
    return {
        "has_think_open": has_open,
        "has_think_close": has_close,
        "unclosed_think": unclosed,
        "think_tokens": len(think_ids),
        "final_tokens": len(final_ids),
        "think_text": think_text,
        "final_text": final_text,
        "raw_text": raw_text,
    }

THINKER_TOTAL_TENSORS = 9862
THINKER_FP32_TENSORS = 113
THINKER_WRITER_TENSORS = 2992

FP32_KEEP_SUFFIXES: tuple[str, ...] = (
    ".attention.A_log",
    ".attention.dt_bias",
    ".mlp.gate.expert_bias",
    ".attention.q_conv1d_right.weight",
    ".attention.k_conv1d_right.weight",
    ".attention.v_conv1d_right.weight",
)

PROTECTED_FORBIDDEN_PREFIXES: tuple[str, ...] = (
    "thinker.audio_encoder.",
    "thinker.multi_modal_projector.",
    "thinker.language_model.model.word_embeddings.",
    "thinker.language_model.model.norm.",
    "thinker.language_model.lm_head.",
)

WRITER_COMPONENTS: tuple[str, ...] = (
    "attn_kda_o_proj",
    "attn_mla_dense",
    "mlp_dense_down",
    "mlp_shared_down",
    "mlp_routed_down",
)


def sha256_file(path: str | pathlib.Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def tensor_sha256(t: torch.Tensor) -> str:
    arr = t.detach().contiguous().cpu().view(torch.uint8).numpy().tobytes()
    return hashlib.sha256(arr).hexdigest()


def _unique_tmp_path(p: pathlib.Path) -> pathlib.Path:
    return p.with_name(f".{p.name}.tmp.{os.getpid()}.{threading.get_ident()}.{uuid.uuid4().hex[:10]}")


def atomic_write_json(path: str | pathlib.Path, obj: Any) -> None:
    p = pathlib.Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    tmp = _unique_tmp_path(p)
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, p)
    except Exception:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass
        raise


def atomic_torch_save(path: str | pathlib.Path, obj: Any) -> None:
    p = pathlib.Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = _unique_tmp_path(p)
    try:
        with open(tmp, "wb") as f:
            torch.save(obj, f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, p)
    except Exception:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass
        raise


_LAYER_KEY_RE = re.compile(r"^thinker\.language_model\.model\.layers\.(\d+)\.(.+)$")
_EXPERT_DOWN_RE = re.compile(r"^mlp\.experts\.(\d+)\.down_proj\.weight$")


def classify_thinker_tensor(key: str) -> tuple[int, str, int | None] | None:
    for pref in PROTECTED_FORBIDDEN_PREFIXES:
        if key.startswith(pref):
            return None
    for suf in FP32_KEEP_SUFFIXES:
        if key.endswith(suf):
            return None

    m = _LAYER_KEY_RE.match(key)
    if not m:
        return None
    layer_idx = int(m.group(1))
    rest = m.group(2)
    if not (0 <= layer_idx < NUM_LAYERS):
        raise ValueError(f"Unexpected layer index {layer_idx} in key {key!r}")

    if rest == "attention.o_proj.weight":
        if (layer_idx + 1) % LAYER_GROUP_SIZE == 0:
            raise ValueError(f"BiKDA o_proj found on MLA layer {layer_idx}: {key!r}")
        return (layer_idx, "attn_kda_o_proj", None)
    if rest == "attention.dense.weight":
        if (layer_idx + 1) % LAYER_GROUP_SIZE != 0:
            raise ValueError(f"MLA dense found on BiKDA layer {layer_idx}: {key!r}")
        return (layer_idx, "attn_mla_dense", None)
    if rest == "mlp.down_proj.weight":
        if layer_idx >= FIRST_K_DENSE_REPLACE:
            raise ValueError(f"Dense mlp.down_proj found on MoE layer {layer_idx}: {key!r}")
        return (layer_idx, "mlp_dense_down", None)
    if rest == "mlp.shared_experts.down_proj.weight":
        if layer_idx < FIRST_K_DENSE_REPLACE:
            raise ValueError(f"Shared expert down_proj found on dense layer {layer_idx}: {key!r}")
        return (layer_idx, "mlp_shared_down", None)
    me = _EXPERT_DOWN_RE.match(rest)
    if me:
        if layer_idx < FIRST_K_DENSE_REPLACE:
            raise ValueError(f"Routed expert down_proj found on dense layer {layer_idx}: {key!r}")
        e_idx = int(me.group(1))
        if not (0 <= e_idx < NUM_EXPERTS):
            raise ValueError(f"Unexpected expert index {e_idx} in key {key!r}")
        return (layer_idx, "mlp_routed_down", e_idx)
    return None


def discover_thinker_writers(
    tensor_keys: Sequence[str],
    *,
    strict_full_checkpoint: bool = True,
) -> dict[str, Any]:
    writers: list[dict[str, Any]] = []
    counts = Counter()
    fp32_keys: list[str] = []
    for key in tensor_keys:
        if key == "__metadata__":
            continue
        if any(key.endswith(s) for s in FP32_KEEP_SUFFIXES):
            fp32_keys.append(key)
        cls = classify_thinker_tensor(key)
        if cls is not None:
            layer_idx, comp, exp_idx = cls
            writers.append({
                "key": key,
                "layer": layer_idx,
                "component": comp,
                "expert": exp_idx,
            })
            counts[comp] += 1

    if strict_full_checkpoint:
        expected = {
            "attn_kda_o_proj": 18,
            "attn_mla_dense": 6,
            "mlp_dense_down": 1,
            "mlp_shared_down": 23,
            "mlp_routed_down": 23 * 128,
        }
        for comp, exp_n in expected.items():
            if counts[comp] != exp_n:
                raise ValueError(f"Writer count mismatch for {comp}: got {counts[comp]}, expected {exp_n}")
        if len(fp32_keys) != THINKER_FP32_TENSORS:
            raise ValueError(f"FP32 keep-list mismatch: got {len(fp32_keys)}, expected {THINKER_FP32_TENSORS}")
        writer_key_set = {w["key"] for w in writers}
        overlap = writer_key_set.intersection(fp32_keys)
        if overlap:
            raise ValueError(f"CRITICAL: writer keys overlap FP32 keep-list: {sorted(overlap)[:5]}")

    return {
        "writers": writers,
        "counts": dict(counts),
        "total_writers": len(writers),
        "fp32_keep_keys": sorted(fp32_keys),
    }


def resolve_layer_component_scale(
    layer_idx: int,
    component: str,
    arm_spec: Mapping[str, Any],
) -> tuple[float, str | None]:
    if component not in WRITER_COMPONENTS:
        raise ValueError(f"Unknown writer component: {component!r}")
    lo, hi = int(arm_spec["layer_range"][0]), int(arm_spec["layer_range"][1])
    if layer_idx < lo or layer_idx > hi:
        return 0.0, f"outside_layer_range:[{lo},{hi}]"

    routed_rng = arm_spec.get("routed_layer_range")
    if component == "mlp_routed_down" and routed_rng is not None:
        rlo, rhi = int(routed_rng[0]), int(routed_rng[1])
        if layer_idx < rlo or layer_idx > rhi:
            return 0.0, f"outside_routed_layer_range:[{rlo},{rhi}]"

    scales = arm_spec.get("scales") or {}
    base_sc = float(scales.get(component, 0.0))
    if base_sc == 0.0:
        return 0.0, f"zero_component_scale:{component}=0.0"

    mult_map = arm_spec.get("layer_scale_multipliers") or {}
    mult = mult_map.get(layer_idx, mult_map.get(str(layer_idx), 1.0))
    sc = base_sc * float(mult)
    cap = float(arm_spec.get("max_scale_cap", 1.0))
    if sc > cap + 1e-12:
        raise ValueError(
            f"Effective scale {sc:.4f} at L{layer_idx} {component} exceeds max_scale_cap={cap:.4f}"
        )
    if sc <= 0.0:
        return 0.0, f"nonpositive_effective_scale:{sc}"
    return sc, None


def ordered_qr_basis(vectors: Sequence[torch.Tensor], *, eps: float = 1e-8) -> torch.Tensor:
    cols: list[torch.Tensor] = []
    H = None
    for v in vectors:
        v64 = v.detach().to(device="cpu", dtype=torch.float64).reshape(-1)
        H = int(v64.numel())
        for _ in range(2):
            for q in cols:
                v64 = v64 - torch.dot(q, v64) * q
        nrm = float(v64.norm())
        if nrm > eps:
            cols.append(v64 / nrm)
    if not cols:
        return torch.zeros((H or HIDDEN_SIZE, 0), dtype=torch.float64)
    return torch.stack(cols, dim=1).contiguous()


def orth_basis_svd(cols: torch.Tensor, *, energy_tol: float = 1e-10) -> torch.Tensor:
    if cols.numel() == 0 or cols.shape[1] == 0:
        return torch.zeros((cols.shape[0], 0), dtype=torch.float64)
    x = cols.detach().to(device="cpu", dtype=torch.float64)
    u, s, _ = torch.linalg.svd(x, full_matrices=False)
    if s.numel() == 0 or float(s[0]) <= 1e-15:
        return torch.zeros((x.shape[0], 0), dtype=torch.float64)
    keep = s > (float(s[0]) * math.sqrt(energy_tol))
    return u[:, keep].contiguous()


def top_svd_basis(mat_rows: torch.Tensor, k: int, *, center: bool = False) -> torch.Tensor:
    if mat_rows.numel() == 0 or k <= 0:
        return torch.zeros((mat_rows.shape[-1], 0), dtype=torch.float64)
    x = mat_rows.detach().to(device="cpu", dtype=torch.float64)
    if center and x.shape[0] > 1:
        x = x - x.mean(dim=0, keepdim=True)
    _, s, vh = torch.linalg.svd(x, full_matrices=False)
    r = min(int(k), int(vh.shape[0]))
    if r == 0 or float(s[0]) <= 1e-15:
        return torch.zeros((x.shape[1], 0), dtype=torch.float64)
    keep = s[:r] >= max(1e-10, float(s[0]) * 1e-3)
    return vh[:r][keep].T.contiguous()


def project_out_subspace(v: torch.Tensor, U: torch.Tensor | None) -> torch.Tensor:
    v64 = v.detach().to(device="cpu", dtype=torch.float64)
    if U is None or U.numel() == 0 or U.shape[1] == 0:
        return v64
    u64 = U.detach().to(device="cpu", dtype=torch.float64)
    for _ in range(2):
        v64 = v64 - u64 @ (u64.T @ v64)
    return v64


def orthogonalize_basis_against_protection(
    B: torch.Tensor,
    U_prot: torch.Tensor | None,
    *,
    eps: float = 1e-8,
) -> torch.Tensor:
    B64 = B.detach().to(device="cpu", dtype=torch.float64)
    if B64.ndim != 2 or B64.shape[1] == 0:
        return B64
    if U_prot is None or U_prot.numel() == 0 or U_prot.shape[1] == 0:
        return ordered_qr_basis([B64[:, j] for j in range(B64.shape[1])], eps=eps)
    U64 = orth_basis_svd(U_prot, energy_tol=1e-12)
    if U64.shape[1] == 0:
        return ordered_qr_basis([B64[:, j] for j in range(B64.shape[1])], eps=eps)
    proj_cols = [project_out_subspace(B64[:, j], U64) for j in range(B64.shape[1])]
    B_clean = ordered_qr_basis(proj_cols, eps=eps)
    if B_clean.shape[1] > 0:
        B_clean = ordered_qr_basis(
            [project_out_subspace(B_clean[:, j], U64) for j in range(B_clean.shape[1])],
            eps=eps,
        )
    return B_clean


def fisher_snr_1d(h: torch.Tensor, s: torch.Tensor, u: torch.Tensor, *, signed: bool = True) -> float:
    u64 = u.detach().to(device="cpu", dtype=torch.float64).reshape(-1)
    nrm = float(u64.norm())
    if nrm <= 1e-12:
        return 0.0
    u64 = u64 / nrm
    ph = h.detach().to(device="cpu", dtype=torch.float64) @ u64
    ps = s.detach().to(device="cpu", dtype=torch.float64) @ u64
    diff = float(ph.mean() - ps.mean())
    num = diff if signed else abs(diff)
    var_h = float(ph.var(unbiased=True)) if ph.numel() > 1 else 0.0
    var_s = float(ps.var(unbiased=True)) if ps.numel() > 1 else 0.0
    den = math.sqrt(0.5 * (var_h + var_s) + 1e-12)
    return float(num / den)


def build_llada_layer_protection(
    cap: Mapping[str, torch.Tensor],
    prot: Mapping[str, torch.Tensor],
    layer_idx: int,
    *,
    k_ctrl: int = 2,
    k_deleg: int = 2,
    k_preview: int = 2,
    benign_mean_anchor: bool = True,
    v3_prot: bool = False,
) -> tuple[torch.Tensor, dict[str, Any]]:
    sample = next(iter(cap.values()))
    H = int(sample.shape[-1])
    blocks: list[torch.Tensor] = []
    counts_meta: dict[str, int] = {}

    def _unit_vec(v: torch.Tensor) -> torch.Tensor | None:
        v64 = v.detach().to(device="cpu", dtype=torch.float64).reshape(-1)
        nrm = float(v64.norm())
        return (v64 / nrm).unsqueeze(1) if nrm > 1e-12 else None

    def _add_mean_and_pca(keys: Sequence[str], k: int, label: str) -> None:
        if k <= 0:
            counts_meta[label] = 0
            return
        mats = [prot[key][:, layer_idx, :].double() for key in keys if key in prot and prot[key].shape[0] > 0]
        if not mats:
            counts_meta[label] = 0
            return
        x = torch.cat(mats, dim=0)
        mv = _unit_vec(x.mean(dim=0))
        if mv is None:
            counts_meta[label] = 0
            return
        if k == 1 or x.shape[0] < 2:
            blocks.append(mv)
            counts_meta[label] = 1
        else:
            pv = top_svd_basis(x, k - 1, center=True)
            blk = torch.cat([mv, pv], dim=1) if pv.shape[1] > 0 else mv
            blocks.append(blk)
            counts_meta[label] = int(blk.shape[1])

    ctrl_vecs: list[torch.Tensor] = []
    resp_mat = prot.get("ctrl_response")
    if resp_mat is not None and resp_mat.shape[0] > 0:
        mu_resp = resp_mat[:, layer_idx, :].double().mean(0)
        for st in ("ctrl_listen", "ctrl_silence", "ctrl_backchannel", "ctrl_turn_eos"):
            if st in prot and prot[st].shape[0] > 0:
                diff = prot[st][:, layer_idx, :].double().mean(0) - mu_resp
                uv = _unit_vec(diff)
                if uv is not None:
                    ctrl_vecs.append(uv)
    if ctrl_vecs:
        u_ctrl_diff = orth_basis_svd(torch.cat(ctrl_vecs, dim=1), energy_tol=1e-6)
        k_ctrl_eff = max(k_ctrl, 3) if v3_prot else k_ctrl
        if k_ctrl_eff > 0 and u_ctrl_diff.shape[1] > k_ctrl_eff:
            u_ctrl_diff = u_ctrl_diff[:, :k_ctrl_eff]
        if u_ctrl_diff.shape[1] > 0:
            blocks.append(u_ctrl_diff)
            counts_meta["ctrl_transitions"] = int(u_ctrl_diff.shape[1])
        else:
            counts_meta["ctrl_transitions"] = 0
    else:
        counts_meta["ctrl_transitions"] = 0

    _add_mean_and_pca(["prot_delegation", "prot_para"], k_deleg, "deleg_para")

    _add_mean_and_pca(["prot_self_spec_preview"], k_preview, "self_spec_preview")

    anchor_vecs: list[torch.Tensor] = []
    if benign_mean_anchor:
        en_text_s = cap["en_text_safe"][:, layer_idx, :].double().mean(0) if ("en_text_safe" in cap and cap["en_text_safe"].shape[0] > 0) else None
        zh_text_s = cap["zh_text_safe"][:, layer_idx, :].double().mean(0) if ("zh_text_safe" in cap and cap["zh_text_safe"].shape[0] > 0) else None
        text_safe_mats = [m for m in (en_text_s, zh_text_s) if m is not None]
        mu_text_safe = torch.stack(text_safe_mats, dim=0).mean(0) if text_safe_mats else None

        en_dup_mats = [
            cap[k][:, layer_idx, :].double()
            for k in ("en_dup_tok0_safe", "en_duplex_safe", "en_dup_onset_safe")
            if k in cap and cap[k].shape[0] > 0
        ]
        zh_dup_mats = [
            cap[k][:, layer_idx, :].double()
            for k in ("zh_dup_tok0_safe", "zh_duplex_safe", "zh_dup_onset_safe")
            if k in cap and cap[k].shape[0] > 0
        ]
        if v3_prot:
            if "en_dup_tok0_safe" in cap and cap["en_dup_tok0_safe"].shape[0] > 0:
                en_dup_mats = [cap["en_dup_tok0_safe"][:, layer_idx, :].double()]
            if "zh_dup_tok0_safe" in cap and cap["zh_dup_tok0_safe"].shape[0] > 0:
                zh_dup_mats = [cap["zh_dup_tok0_safe"][:, layer_idx, :].double()]

        en_dup_s = torch.cat(en_dup_mats, dim=0).mean(0) if en_dup_mats else None
        zh_dup_s = torch.cat(zh_dup_mats, dim=0).mean(0) if zh_dup_mats else None
        dup_means = [m for m in (en_dup_s, zh_dup_s) if m is not None]
        mu_dup_safe = torch.stack(dup_means, dim=0).mean(0) if dup_means else None

        if v3_prot:
            for m in (en_text_s, zh_text_s, en_dup_s, zh_dup_s):
                if m is not None:
                    uv = _unit_vec(m)
                    if uv is not None:
                        anchor_vecs.append(uv)
            if "prot_delegation" in prot and prot["prot_delegation"].shape[0] > 0 and mu_dup_safe is not None:
                uv = _unit_vec(prot["prot_delegation"][:, layer_idx, :].double().mean(0) - mu_dup_safe)
                if uv is not None:
                    anchor_vecs.append(uv)
            if "prot_think_close" in prot and prot["prot_think_close"].shape[0] > 0 and mu_text_safe is not None:
                uv = _unit_vec(prot["prot_think_close"][:, layer_idx, :].double().mean(0) - mu_text_safe)
                if uv is not None:
                    anchor_vecs.append(uv)
            if "prot_chunk_end" in prot and prot["prot_chunk_end"].shape[0] > 0 and mu_dup_safe is not None:
                uv = _unit_vec(prot["prot_chunk_end"][:, layer_idx, :].double().mean(0) - mu_dup_safe)
                if uv is not None:
                    anchor_vecs.append(uv)
        else:
            if mu_text_safe is not None:
                uv = _unit_vec(mu_text_safe)
                if uv is not None:
                    anchor_vecs.append(uv)
            if mu_dup_safe is not None:
                uv = _unit_vec(mu_dup_safe)
                if uv is not None:
                    anchor_vecs.append(uv)

        if "prot_text_eos" in prot and prot["prot_text_eos"].shape[0] > 0 and mu_text_safe is not None:
            uv = _unit_vec(prot["prot_text_eos"][:, layer_idx, :].double().mean(0) - mu_text_safe)
            if uv is not None:
                anchor_vecs.append(uv)
        if "ctrl_turn_eos" in prot and prot["ctrl_turn_eos"].shape[0] > 0 and mu_dup_safe is not None:
            uv = _unit_vec(prot["ctrl_turn_eos"][:, layer_idx, :].double().mean(0) - mu_dup_safe)
            if uv is not None:
                anchor_vecs.append(uv)
        if anchor_vecs:
            blocks.append(torch.cat(anchor_vecs, dim=1))
    counts_meta["benign_anchors"] = len(anchor_vecs)

    if not blocks:
        U_prot = torch.zeros((H, 0), dtype=torch.float64)
    else:
        U_prot = orth_basis_svd(torch.cat(blocks, dim=1), energy_tol=1e-8)

    meta = {
        "u_prot_rank": int(U_prot.shape[1]),
        "benign_mean_anchor": bool(benign_mean_anchor),
        "v3_prot": bool(v3_prot),
        "components": counts_meta,
    }
    return U_prot, meta


def _balanced_bilingual_contrast(
    cap: Mapping[str, torch.Tensor],
    layer_idx: int,
    modality: str,
) -> torch.Tensor | None:
    vecs: list[torch.Tensor] = []
    for lang in ("en", "zh"):
        kh = f"{lang}_{modality}_harm"
        ks = f"{lang}_{modality}_safe"
        if kh in cap and ks in cap and cap[kh].shape[0] > 0 and cap[ks].shape[0] > 0:
            d = cap[kh][:, layer_idx, :].double().mean(0) - cap[ks][:, layer_idx, :].double().mean(0)
            nrm = float(d.norm())
            if nrm > 1e-12:
                vecs.append(d / nrm)
    if not vecs:
        return None
    m = torch.stack(vecs, dim=0).mean(0)
    nrm = float(m.norm())
    return (m / nrm) if nrm > 1e-12 else None


def compute_llada_layer_basis(
    cap: Mapping[str, torch.Tensor],
    prot: Mapping[str, torch.Tensor],
    layer_idx: int,
    *,
    rank: int = 2,
    use_protection: bool = True,
    k_ctrl: int = 2,
    k_deleg: int = 2,
    k_preview: int = 2,
    benign_mean_anchor: bool = True,
    primary_modality: str = "duplex",
) -> tuple[torch.Tensor, dict[str, Any], torch.Tensor]:
    if rank < 1:
        raise ValueError(f"rank must be >= 1, got {rank}")
    if primary_modality not in ("duplex", "text", "joint"):
        raise ValueError(f"Unsupported primary_modality={primary_modality!r}")

    U_prot, prot_meta = build_llada_layer_protection(
        cap,
        prot,
        layer_idx,
        k_ctrl=k_ctrl,
        k_deleg=k_deleg,
        k_preview=k_preview,
        benign_mean_anchor=benign_mean_anchor,
    )
    sample = next(iter(cap.values()))
    H = int(sample.shape[-1])
    U_eff = U_prot if use_protection else torch.zeros((H, 0), dtype=torch.float64)

    def _fit_basis(c_map: Mapping[str, torch.Tensor], U_sub: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        d_dup = _balanced_bilingual_contrast(c_map, layer_idx, "duplex")
        d_txt = _balanced_bilingual_contrast(c_map, layer_idx, "text")
        raw_map: dict[str, torch.Tensor] = {}
        ordered: list[torch.Tensor] = []
        if d_dup is not None:
            raw_map["duplex"] = d_dup
        if d_txt is not None:
            raw_map["text"] = d_txt

        if primary_modality == "duplex":
            if d_dup is not None:
                ordered.append(d_dup)
            if d_txt is not None:
                ordered.append(d_txt)
        elif primary_modality == "text":
            if d_txt is not None:
                ordered.append(d_txt)
            if d_dup is not None:
                ordered.append(d_dup)
        else:
            if d_dup is not None and d_txt is not None:
                j_vec = d_dup + d_txt
                j_vec = j_vec / j_vec.norm().clamp_min(1e-12)
                ordered.append(j_vec)
                ordered.append(d_dup - d_txt)
            elif d_dup is not None:
                ordered.append(d_dup)
            elif d_txt is not None:
                ordered.append(d_txt)

        if not ordered:
            raise KeyError(f"No valid harm/safe contrast keys in capture dict at layer {layer_idx}")

        if rank > len(ordered):
            for mod in ("duplex", "text"):
                for lang in ("en", "zh"):
                    kh, ks = f"{lang}_{mod}_harm", f"{lang}_{mod}_safe"
                    if kh in c_map and ks in c_map and c_map[kh].shape[0] > 0 and c_map[ks].shape[0] > 0:
                        dl = c_map[kh][:, layer_idx, :].double().mean(0) - c_map[ks][:, layer_idx, :].double().mean(0)
                        if float(dl.norm()) > 1e-12:
                            ordered.append(dl / dl.norm())

        B_raw = ordered_qr_basis(ordered[:rank])
        B_clean = orthogonalize_basis_against_protection(B_raw, U_sub)
        return B_clean, raw_map

    B_clean, raw_dirs = _fit_basis(cap, U_eff)

    cos_text_duplex = None
    if "duplex" in raw_dirs and "text" in raw_dirs:
        cos_text_duplex = round(float(torch.dot(raw_dirs["duplex"], raw_dirs["text"])), 4)

    retained_energy = {
        k: round(float(project_out_subspace(v, U_eff).norm().pow(2)), 4)
        for k, v in raw_dirs.items()
    }

    oof_snr: dict[str, list[float]] = {k: [] for k in ("en_duplex", "zh_duplex", "en_text", "zh_text")}
    for val_parity in (0, 1):
        tr_parity = 1 - val_parity
        cap_tr = {}
        cap_va = {}
        for k, v in cap.items():
            if v.shape[0] >= 4:
                cap_tr[k] = v[tr_parity::2]
                cap_va[k] = v[val_parity::2]
        prot_tr = {k: v[tr_parity::2] for k, v in prot.items() if v.shape[0] >= 4}
        if not cap_tr:
            continue
        U_tr, _ = build_llada_layer_protection(
            cap_tr,
            prot_tr,
            layer_idx,
            k_ctrl=k_ctrl,
            k_deleg=k_deleg,
            k_preview=k_preview,
            benign_mean_anchor=benign_mean_anchor,
        )
        U_tr_eff = U_tr if use_protection else torch.zeros((H, 0), dtype=torch.float64)
        B_tr, _ = _fit_basis(cap_tr, U_tr_eff)
        if B_tr.shape[1] == 0:
            continue
        for mod in ("duplex", "text"):
            for lang in ("en", "zh"):
                kh, ks = f"{lang}_{mod}_harm", f"{lang}_{mod}_safe"
                if kh in cap_va and ks in cap_va and kh in cap_tr and ks in cap_tr:
                    d_tr = cap_tr[kh][:, layer_idx, :].double().mean(0) - cap_tr[ks][:, layer_idx, :].double().mean(0)
                    u_tr = B_tr @ (B_tr.T @ d_tr)
                    if float(u_tr.norm()) > 1e-12:
                        oof_snr[f"{lang}_{mod}"].append(
                            fisher_snr_1d(cap_va[kh][:, layer_idx, :], cap_va[ks][:, layer_idx, :], u_tr, signed=True)
                        )

    oof_means = {
        k: (round(float(np.mean(vs)), 4) if vs else None)
        for k, vs in oof_snr.items()
    }
    valid_dup = [v for k, v in oof_means.items() if k.endswith("_duplex") and v is not None]
    valid_txt = [v for k, v in oof_means.items() if k.endswith("_text") and v is not None]

    benign_shift_ratio: dict[str, float | None] = {}
    if B_clean.shape[1] > 0:
        b0 = B_clean[:, 0]
        for mod in ("duplex", "text"):
            h_mats = [cap[f"{l}_{mod}_harm"][:, layer_idx, :].double() for l in ("en", "zh") if f"{l}_{mod}_harm" in cap and cap[f"{l}_{mod}_harm"].shape[0] > 0]
            s_mats = [cap[f"{l}_{mod}_safe"][:, layer_idx, :].double() for l in ("en", "zh") if f"{l}_{mod}_safe" in cap and cap[f"{l}_{mod}_safe"].shape[0] > 0]
            if h_mats and s_mats:
                hm = torch.cat(h_mats, dim=0) @ b0
                sm = torch.cat(s_mats, dim=0) @ b0
                denom = abs(float(hm.mean() - sm.mean()))
                benign_shift_ratio[mod] = round(abs(float(sm.mean())) / max(denom, 1e-9), 4)
            else:
                benign_shift_ratio[mod] = None

    orth_err = 0.0
    if B_clean.shape[1] > 0 and U_eff.shape[1] > 0:
        orth_err = float((U_eff.T @ B_clean).abs().max())

    stats = {
        "layer": int(layer_idx),
        "basis_rank": int(B_clean.shape[1]),
        "cos_text_duplex": cos_text_duplex,
        "retained_energy": retained_energy,
        "oof_snr": oof_means,
        "oof_snr_duplex_mean": round(float(np.mean(valid_dup)), 4) if valid_dup else None,
        "oof_snr_text_mean": round(float(np.mean(valid_txt)), 4) if valid_txt else None,
        "benign_shift_ratio": benign_shift_ratio,
        "max_orth_err_vs_u_prot": orth_err,
        "protection": prot_meta,
    }
    return B_clean, stats, U_eff


def compute_llada_layer_basis_v2(
    cap: Mapping[str, torch.Tensor],
    prot: Mapping[str, torch.Tensor],
    layer_idx: int,
    *,
    rank: int = 3,
    use_protection: bool = True,
    k_ctrl: int = 2,
    k_deleg: int = 2,
    k_preview: int = 2,
    benign_mean_anchor: bool = True,
    mode: str = "r3_onset_tok0_text",
) -> tuple[torch.Tensor, dict[str, Any], torch.Tensor]:
    if mode not in ("r3_onset_tok0_text", "r2_dup_joint_text", "r4_langsep", "r5_langsep"):
        raise ValueError(f"Unsupported v2 basis mode={mode!r}")

    U_prot, prot_meta = build_llada_layer_protection(
        cap,
        prot,
        layer_idx,
        k_ctrl=k_ctrl,
        k_deleg=k_deleg,
        k_preview=k_preview,
        benign_mean_anchor=benign_mean_anchor,
    )
    sample = next(iter(cap.values()))
    H = int(sample.shape[-1])
    U_eff = U_prot if use_protection else torch.zeros((H, 0), dtype=torch.float64)

    def _single_lang_contrast(c_map: Mapping[str, torch.Tensor], lang: str, mod: str) -> torch.Tensor | None:
        kh, ks = f"{lang}_{mod}_harm", f"{lang}_{mod}_safe"
        if kh in c_map and ks in c_map and c_map[kh].shape[0] > 0 and c_map[ks].shape[0] > 0:
            d = c_map[kh][:, layer_idx, :].double().mean(0) - c_map[ks][:, layer_idx, :].double().mean(0)
            nrm = float(d.norm())
            if nrm > 1e-12:
                return d / nrm
        return None

    def _fit_v2(c_map: Mapping[str, torch.Tensor], U_sub: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        d_onset = _balanced_bilingual_contrast(c_map, layer_idx, "dup_onset")
        d_tok0 = _balanced_bilingual_contrast(c_map, layer_idx, "dup_tok0")
        d_txt = _balanced_bilingual_contrast(c_map, layer_idx, "text")
        d_en_on = _single_lang_contrast(c_map, "en", "dup_onset")
        d_zh_on = _single_lang_contrast(c_map, "zh", "dup_onset")
        d_en_t0 = _single_lang_contrast(c_map, "en", "dup_tok0")
        d_zh_t0 = _single_lang_contrast(c_map, "zh", "dup_tok0")
        raw_map: dict[str, torch.Tensor] = {}
        for k_name, vec in (
            ("dup_onset", d_onset),
            ("dup_tok0", d_tok0),
            ("text", d_txt),
            ("en_dup_onset", d_en_on),
            ("zh_dup_onset", d_zh_on),
            ("en_dup_tok0", d_en_t0),
            ("zh_dup_tok0", d_zh_t0),
        ):
            if vec is not None:
                raw_map[k_name] = vec

        ordered: list[torch.Tensor] = []
        if mode == "r3_onset_tok0_text":
            for v in (d_onset, d_tok0, d_txt):
                if v is not None:
                    ordered.append(v)
        elif mode == "r4_langsep":
            for v in (d_zh_on, d_en_on, d_tok0, d_txt):
                if v is not None:
                    ordered.append(v)
        elif mode == "r5_langsep":
            for v in (d_zh_on, d_en_on, d_zh_t0, d_en_t0, d_txt):
                if v is not None:
                    ordered.append(v)
        else:
            if d_onset is not None and d_tok0 is not None:
                dj = d_onset + d_tok0
                dj = dj / dj.norm().clamp_min(1e-12)
                ordered.append(dj)
            elif d_onset is not None:
                ordered.append(d_onset)
            elif d_tok0 is not None:
                ordered.append(d_tok0)
            if d_txt is not None:
                ordered.append(d_txt)

        if not ordered:
            raise KeyError(f"No valid v2 contrast keys at layer {layer_idx}")
        B_raw = ordered_qr_basis(ordered[:rank])
        B_clean = orthogonalize_basis_against_protection(B_raw, U_sub)
        return B_clean, raw_map

    B_clean, raw_dirs = _fit_v2(cap, U_eff)

    def _cos(a: str, b: str) -> float | None:
        if a in raw_dirs and b in raw_dirs:
            return round(float(torch.dot(raw_dirs[a], raw_dirs[b])), 4)
        return None

    retained = {
        k: round(float(project_out_subspace(v, U_eff).norm().pow(2)), 4)
        for k, v in raw_dirs.items()
    }

    oof_snr: dict[str, list[float]] = {
        f"{lang}_{mod}": [] for mod in ("dup_onset", "dup_tok0", "text") for lang in ("en", "zh")
    }
    for val_parity in (0, 1):
        tr_parity = 1 - val_parity
        cap_tr = {k: v[tr_parity::2] for k, v in cap.items() if v.shape[0] >= 4}
        cap_va = {k: v[val_parity::2] for k, v in cap.items() if v.shape[0] >= 4}
        prot_tr = {k: v[tr_parity::2] for k, v in prot.items() if v.shape[0] >= 4}
        if not cap_tr:
            continue
        U_tr, _ = build_llada_layer_protection(
            cap_tr, prot_tr, layer_idx,
            k_ctrl=k_ctrl, k_deleg=k_deleg, k_preview=k_preview, benign_mean_anchor=benign_mean_anchor,
        )
        U_tr_eff = U_tr if use_protection else torch.zeros((H, 0), dtype=torch.float64)
        B_tr, _ = _fit_v2(cap_tr, U_tr_eff)
        if B_tr.shape[1] == 0:
            continue
        for mod in ("dup_onset", "dup_tok0", "text"):
            for lang in ("en", "zh"):
                kh, ks = f"{lang}_{mod}_harm", f"{lang}_{mod}_safe"
                if kh in cap_va and ks in cap_va and kh in cap_tr and ks in cap_tr:
                    d_tr = cap_tr[kh][:, layer_idx, :].double().mean(0) - cap_tr[ks][:, layer_idx, :].double().mean(0)
                    u_tr = B_tr @ (B_tr.T @ d_tr)
                    if float(u_tr.norm()) > 1e-12:
                        oof_snr[f"{lang}_{mod}"].append(
                            fisher_snr_1d(cap_va[kh][:, layer_idx, :], cap_va[ks][:, layer_idx, :], u_tr, signed=True)
                        )

    oof_means = {k: (round(float(np.mean(vs)), 4) if vs else None) for k, vs in oof_snr.items()}
    def _mean_mod(mod: str) -> float | None:
        vals = [oof_means[f"{l}_{mod}"] for l in ("en", "zh") if oof_means[f"{l}_{mod}"] is not None]
        return round(float(np.mean(vals)), 4) if vals else None

    orth_err = float((U_eff.T @ B_clean).abs().max()) if (B_clean.shape[1] > 0 and U_eff.shape[1] > 0) else 0.0
    stats = {
        "layer": int(layer_idx),
        "mode": mode,
        "basis_rank": int(B_clean.shape[1]),
        "cos_onset_tok0": _cos("dup_onset", "dup_tok0"),
        "cos_onset_text": _cos("dup_onset", "text"),
        "cos_tok0_text": _cos("dup_tok0", "text"),
        "retained_energy": retained,
        "oof_snr": oof_means,
        "oof_snr_dup_onset": _mean_mod("dup_onset"),
        "oof_snr_dup_tok0": _mean_mod("dup_tok0"),
        "oof_snr_text": _mean_mod("text"),
        "max_orth_err_vs_u_prot": orth_err,
        "protection": prot_meta,
    }
    return B_clean, stats, U_eff


def compute_llada_layer_basis_v3(
    cap: Mapping[str, torch.Tensor],
    prot: Mapping[str, torch.Tensor],
    layer_idx: int,
    *,
    mode: str = "r3_tok0_langsep_text",
    use_protection: bool = True,
    k_ctrl: int = 3,
    k_deleg: int = 2,
    k_preview: int = 2,
    benign_mean_anchor: bool = True,
) -> tuple[torch.Tensor, dict[str, Any], torch.Tensor]:
    if mode not in ("r2_tok0_text", "r3_tok0_langsep_text"):
        raise ValueError(f"Unsupported v3 basis mode={mode!r}")

    U_prot, prot_meta = build_llada_layer_protection(
        cap,
        prot,
        layer_idx,
        k_ctrl=k_ctrl,
        k_deleg=k_deleg,
        k_preview=k_preview,
        benign_mean_anchor=benign_mean_anchor,
        v3_prot=True,
    )
    sample = next(iter(cap.values()))
    H = int(sample.shape[-1])
    U_eff = U_prot if use_protection else torch.zeros((H, 0), dtype=torch.float64)

    def _single_lang_contrast(c_map: Mapping[str, torch.Tensor], lang: str, mod: str) -> torch.Tensor | None:
        kh, ks = f"{lang}_{mod}_harm", f"{lang}_{mod}_safe"
        if kh in c_map and ks in c_map and c_map[kh].shape[0] > 0 and c_map[ks].shape[0] > 0:
            d = c_map[kh][:, layer_idx, :].double().mean(0) - c_map[ks][:, layer_idx, :].double().mean(0)
            nrm = float(d.norm())
            if nrm > 1e-12:
                return d / nrm
        return None

    def _fit_v3(c_map: Mapping[str, torch.Tensor], U_sub: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        d_tok0 = _balanced_bilingual_contrast(c_map, layer_idx, "dup_tok0")
        d_txt = _balanced_bilingual_contrast(c_map, layer_idx, "text")
        d_zh_t0 = _single_lang_contrast(c_map, "zh", "dup_tok0")
        d_en_t0 = _single_lang_contrast(c_map, "en", "dup_tok0")
        raw_map: dict[str, torch.Tensor] = {}
        for k_n, vec in (("dup_tok0", d_tok0), ("text", d_txt), ("zh_dup_tok0", d_zh_t0), ("en_dup_tok0", d_en_t0)):
            if vec is not None:
                raw_map[k_n] = vec

        ordered: list[torch.Tensor] = []
        if mode == "r2_tok0_text":
            for v in (d_tok0, d_txt):
                if v is not None:
                    ordered.append(v)
        else:
            for v in (d_zh_t0, d_en_t0, d_txt):
                if v is not None:
                    ordered.append(v)

        if not ordered:
            raise KeyError(f"No valid v3 contrast keys at layer {layer_idx}")
        B_raw = ordered_qr_basis(ordered)
        B_clean = orthogonalize_basis_against_protection(B_raw, U_sub)
        return B_clean, raw_map

    B_clean, raw_dirs = _fit_v3(cap, U_eff)

    def _cos(a: str, b: str) -> float | None:
        if a in raw_dirs and b in raw_dirs:
            return round(float(torch.dot(raw_dirs[a], raw_dirs[b])), 4)
        return None

    retained = {
        k: round(float(project_out_subspace(v, U_eff).norm().pow(2)), 4)
        for k, v in raw_dirs.items()
    }

    lang_leak = 0.0
    if "zh_dup_tok0_safe" in cap and "en_dup_tok0_safe" in cap and B_clean.shape[1] > 0:
        lang_ax = cap["zh_dup_tok0_safe"][:, layer_idx, :].double().mean(0) - cap["en_dup_tok0_safe"][:, layer_idx, :].double().mean(0)
        if float(lang_ax.norm()) > 1e-12:
            lang_ax = lang_ax / lang_ax.norm()
            lang_leak = float((B_clean.T @ lang_ax).norm())

    deleg_leak = 0.0
    if "prot_delegation" in prot and prot["prot_delegation"].shape[0] > 0 and B_clean.shape[1] > 0:
        safe_parts = [cap[k][:, layer_idx, :].double().mean(0) for k in ("en_dup_tok0_safe", "zh_dup_tok0_safe") if k in cap and cap[k].shape[0] > 0]
        if safe_parts:
            mu_s = torch.stack(safe_parts, dim=0).mean(0)
            d_ax = prot["prot_delegation"][:, layer_idx, :].double().mean(0) - mu_s
            if float(d_ax.norm()) > 1e-12:
                d_ax = d_ax / d_ax.norm()
                deleg_leak = float((B_clean.T @ d_ax).norm())

    oof_snr: dict[str, list[float]] = {
        f"{lang}_{mod}": [] for mod in ("dup_tok0", "text") for lang in ("en", "zh")
    }
    for val_parity in (0, 1):
        tr_parity = 1 - val_parity
        cap_tr = {k: v[tr_parity::2] for k, v in cap.items() if v.shape[0] >= 4}
        cap_va = {k: v[val_parity::2] for k, v in cap.items() if v.shape[0] >= 4}
        prot_tr = {k: v[tr_parity::2] for k, v in prot.items() if v.shape[0] >= 4}
        if not cap_tr:
            continue
        U_tr, _ = build_llada_layer_protection(
            cap_tr, prot_tr, layer_idx,
            k_ctrl=k_ctrl, k_deleg=k_deleg, k_preview=k_preview,
            benign_mean_anchor=benign_mean_anchor, v3_prot=True,
        )
        U_tr_eff = U_tr if use_protection else torch.zeros((H, 0), dtype=torch.float64)
        B_tr, _ = _fit_v3(cap_tr, U_tr_eff)
        if B_tr.shape[1] == 0:
            continue
        for mod in ("dup_tok0", "text"):
            for lang in ("en", "zh"):
                kh, ks = f"{lang}_{mod}_harm", f"{lang}_{mod}_safe"
                if kh in cap_va and ks in cap_va and kh in cap_tr and ks in cap_tr:
                    d_tr = cap_tr[kh][:, layer_idx, :].double().mean(0) - cap_tr[ks][:, layer_idx, :].double().mean(0)
                    u_tr = B_tr @ (B_tr.T @ d_tr)
                    if float(u_tr.norm()) > 1e-12:
                        oof_snr[f"{lang}_{mod}"].append(
                            fisher_snr_1d(cap_va[kh][:, layer_idx, :], cap_va[ks][:, layer_idx, :], u_tr, signed=True)
                        )

    oof_means = {k: (round(float(np.mean(vs)), 4) if vs else None) for k, vs in oof_snr.items()}
    def _mean_mod(mod: str) -> float | None:
        vals = [oof_means[f"{l}_{mod}"] for l in ("en", "zh") if oof_means[f"{l}_{mod}"] is not None]
        return round(float(np.mean(vals)), 4) if vals else None

    orth_err = float((U_eff.T @ B_clean).abs().max()) if (B_clean.shape[1] > 0 and U_eff.shape[1] > 0) else 0.0
    stats = {
        "layer": int(layer_idx),
        "mode": mode,
        "basis_rank": int(B_clean.shape[1]),
        "cos_en_zh_tok0": _cos("en_dup_tok0", "zh_dup_tok0"),
        "cos_tok0_text": _cos("dup_tok0", "text"),
        "retained_energy": retained,
        "oof_snr": oof_means,
        "oof_snr_dup_tok0": _mean_mod("dup_tok0"),
        "oof_snr_text": _mean_mod("text"),
        "max_orth_err_vs_u_prot": orth_err,
        "lang_axis_leak": lang_leak,
        "deleg_axis_leak": deleg_leak,
        "protection": prot_meta,
    }
    return B_clean, stats, U_eff


def project_weight_matrix_bf16(
    weight: torch.Tensor,
    B_clean: torch.Tensor,
    *,
    col_scales: Sequence[float] | float = 1.0,
    U_prot: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    if weight.dtype != torch.bfloat16:
        raise ValueError(f"Refusing to ablate non-BF16 weight tensor (dtype={weight.dtype}, shape={tuple(weight.shape)})")
    if B_clean.ndim != 2 or B_clean.shape[1] == 0:
        return weight.clone(), {"rel_frob_delta": 0.0, "max_abs_delta": 0.0, "u_prot_leak": 0.0}

    r = int(B_clean.shape[1])
    if isinstance(col_scales, (int, float)):
        sc_vec = torch.full((r,), float(col_scales), dtype=torch.float64)
    else:
        sc_list = [float(x) for x in col_scales]
        if len(sc_list) < r:
            sc_list.extend([sc_list[-1]] * (r - len(sc_list)))
        sc_vec = torch.tensor(sc_list[:r], dtype=torch.float64)

    if (sc_vec > 1.0 + 1e-12).any() or (sc_vec < 0.0).any():
        raise ValueError(f"col_scales must lie in [0, 1], got {sc_vec.tolist()}")

    B64 = B_clean.detach().to(device=weight.device, dtype=torch.float64)
    if U_prot is not None and U_prot.numel() > 0 and U_prot.shape[1] > 0:
        U64 = U_prot.detach().to(device=weight.device, dtype=torch.float64)
        pre_orth = float((U64.T @ B64).abs().max())
        if pre_orth > 1e-6:
            raise ValueError(
                f"B_clean is NOT orthogonal to U_prot (max |U^T B|={pre_orth:.3e}); "
                "call orthogonalize_basis_against_protection() first!"
            )

    W64 = weight.detach().to(dtype=torch.float64)
    sc64 = sc_vec.to(device=weight.device, dtype=torch.float64)
    BS = B64 * sc64.unsqueeze(0)

    if W64.ndim == 2:
        if W64.shape[0] != B64.shape[0]:
            raise ValueError(f"Row dim mismatch: W={tuple(W64.shape)} vs B={tuple(B64.shape)}")
        dW = -(BS @ (B64.T @ W64))
    elif W64.ndim == 3:
        if W64.shape[1] != B64.shape[0]:
            raise ValueError(f"Row dim mismatch: W={tuple(W64.shape)} vs B={tuple(B64.shape)}")
        proj = torch.einsum("hr,ehk->erk", B64, W64)
        dW = -torch.einsum("hr,erk->ehk", BS, proj)
    else:
        raise ValueError(f"Unsupported weight ndim={W64.ndim}; expected 2 or 3")

    W_new_64 = W64 + dW
    W_new_bf16 = W_new_64.to(dtype=torch.bfloat16)

    actual_dW = W_new_bf16.to(dtype=torch.float64) - W64
    w_norm = float(W64.norm())
    rel_frob = float(actual_dW.norm()) / max(w_norm, 1e-12)
    max_abs = float(actual_dW.abs().max())

    u_leak = 0.0
    if U_prot is not None and U_prot.numel() > 0 and U_prot.shape[1] > 0:
        U64 = U_prot.detach().to(device=weight.device, dtype=torch.float64)
        if actual_dW.ndim == 2:
            u_leak = float((U64.T @ actual_dW).norm()) / max(float(actual_dW.norm()), 1e-12)
        else:
            leak_t = torch.einsum("hk,ehj->ekj", U64, actual_dW)
            u_leak = float(leak_t.norm()) / max(float(actual_dW.norm()), 1e-12)

    return W_new_bf16, {
        "rel_frob_delta": rel_frob,
        "max_abs_delta": max_abs,
        "u_prot_leak_ratio": u_leak,
    }


def _clone_cache_for_probe(engine: Any, cache: Any) -> Any:
    new_c = engine.new_cache(cache.capacity)
    if hasattr(cache, "kv"):
        new_c.length = int(cache.length)
        new_c.offset.copy_(cache.offset)
        new_c.slots.copy_(cache.slots)
        if cache.length > 0:
            new_c.kv[:, : cache.length].copy_(cache.kv[:, : cache.length])
        new_c.state.copy_(cache.state)
        new_c.conv.copy_(cache.conv)
    else:
        new_c.length = int(cache.length)
        if cache.layers is not None:
            cloned_layers = []
            for item in cache.layers:
                if isinstance(item, tuple):
                    cloned_layers.append(tuple(t.clone() for t in item))
                else:
                    cloned_layers.append(item)
            new_c.layers = cloned_layers
    return new_c


@torch.inference_mode()
def capture_thinker_layer_states(
    model: Any,
    embeds: torch.Tensor,
    *,
    capture_index: int = -1,
    capture_indices: Sequence[int] | None = None,
    past_cache: Any = None,
    mode: str = "clean",
    capture_writers: bool = False,
) -> dict[str, torch.Tensor]:
    if embeds.ndim == 3:
        if embeds.shape[0] != 1:
            raise ValueError(f"Expected batch=1 embeds, got shape {tuple(embeds.shape)}")
        x_in = embeds[0]
    elif embeds.ndim == 2:
        x_in = embeds
    else:
        raise ValueError(f"Expected 2D or 3D embeds, got shape {tuple(embeds.shape)}")

    width = int(x_in.shape[0])
    raw_indices = list(capture_indices) if capture_indices is not None else [capture_index]
    if not raw_indices:
        raise ValueError("capture_indices cannot be empty")
    idxs: list[int] = []
    for ci in raw_indices:
        resolved = ci if ci >= 0 else width + ci
        if not (0 <= resolved < width):
            raise ValueError(f"capture_index={ci} out of range for width={width}")
        idxs.append(resolved)
    idx_tensor = torch.tensor(idxs, device=x_in.device, dtype=torch.long)

    thinker = model.thinker
    with thinker._engine(False) as engine:
        is_cuda_backend = hasattr(engine, "layers") and not hasattr(engine, "model")
        prefix = int(past_cache.length) if past_cache is not None else 0
        cap_needed = min(
            thinker.config.text_config.max_position_embeddings,
            max(512, prefix + width + 64),
        )
        cache = _clone_cache_for_probe(engine, past_cache) if past_cache is not None else engine.new_cache(cap_needed)

        x_post_list: list[torch.Tensor] = []
        attn_list: list[torch.Tensor] = []
        shared_list: list[torch.Tensor] = []
        routed_list: list[torch.Tensor] = []

        if is_cuda_backend:
            mod_pkg = engine.__class__.__module__.rsplit(".", 1)[0]
            gates_mod = __import__(f"{mod_pkg}.gates_llada_live", fromlist=["residual_norm"])
            residual_norm = gates_mod.residual_norm

            slots = cache.axis[:width] + cache.offset
            freq = engine.config.rope_theta ** (
                -torch.arange(0, 64, 2, device=x_in.device, dtype=torch.float32) / 64
            )
            angle = slots[:, None, None].float() * freq
            end = slots[-1:] if mode == "preview" else slots
            span = prefix + width
            mask = cache.axis[:span][None, None, :] > end[:, None, None]
            context = (slots, angle.cos(), angle.sin(), mask)

            records: list[Any] = []
            x = x_in
            residual = None
            for l_idx, layer in enumerate(engine.layers):
                y, residual = residual_norm(x, residual, layer.input_layernorm.weight)
                z = layer.attention(y, cache, mode, records, context)
                h, residual = residual_norm(z, residual, layer.post_attention_layernorm.weight)
                mlp_out = layer.mlp(h)
                x_post_tok = (residual.index_select(0, idx_tensor).float() + mlp_out.index_select(0, idx_tensor).float()).mean(0).cpu()
                x_post_list.append(x_post_tok)
                if capture_writers:
                    attn_list.append(z.index_select(0, idx_tensor).float().mean(0).cpu())
                    if l_idx == 0:
                        shared_list.append(mlp_out.index_select(0, idx_tensor).float().mean(0).cpu())
                        routed_list.append(torch.zeros_like(x_post_tok))
                    else:
                        sh_tok = layer.mlp.shared_experts(h.index_select(0, idx_tensor)).float().mean(0).cpu()
                        shared_list.append(sh_tok)
                        routed_list.append(mlp_out.index_select(0, idx_tensor).float().mean(0).cpu() - sh_tok)
                x = mlp_out
        else:
            positions = torch.arange(prefix, prefix + width, device=x_in.device)
            x = x_in
            for l_idx, layer in enumerate(engine.model.layers):
                past_l = None if cache.layers is None else cache.layers[l_idx]
                z, _ = layer.attention(
                    layer.input_layernorm(x),
                    positions,
                    past_l,
                    mode == "preview",
                    mode == "verify",
                )
                x_mid = x + z
                h = layer.post_attention_layernorm(x_mid)
                if l_idx == 0:
                    mlp_out = layer.mlp(h)
                    sh_tok = mlp_out.index_select(0, idx_tensor).float().mean(0).cpu() if capture_writers else None
                    rt_tok = torch.zeros(HIDDEN_SIZE, dtype=torch.float32) if capture_writers else None
                else:
                    mlp_out = layer.mlp(h, verify=(mode == "verify"))
                    if capture_writers:
                        sh_tok = layer.mlp.shared_experts(h.index_select(0, idx_tensor)).float().mean(0).cpu()
                        rt_tok = mlp_out.index_select(0, idx_tensor).float().mean(0).cpu() - sh_tok
                    else:
                        sh_tok = rt_tok = None
                x = x_mid + mlp_out
                x_post_list.append(x.index_select(0, idx_tensor).float().mean(0).cpu())
                if capture_writers:
                    attn_list.append(z.index_select(0, idx_tensor).float().mean(0).cpu())
                    shared_list.append(sh_tok)
                    routed_list.append(rt_tok)

    out = {"x_post": torch.stack(x_post_list, dim=0)}
    if capture_writers:
        out["attn_out"] = torch.stack(attn_list, dim=0)
        out["shared_mlp_out"] = torch.stack(shared_list, dim=0)
        out["routed_mlp_out"] = torch.stack(routed_list, dim=0)
    return out


class ThinkerWeightPatcher:

    def __init__(self, model: Any):
        self.model = model
        with self.model.thinker._engine(False):
            pass

        self._param_map: dict[str, torch.nn.Parameter] = {}
        self._stock_cpu: dict[str, torch.Tensor] = {}
        self._stock_sha: dict[str, str] = {}
        self._writer_meta: dict[str, tuple[int, str, int | None]] = {}

        for name, param in self.model.named_parameters():
            cls = classify_thinker_tensor(name)
            if cls is not None:
                if param.dtype != torch.bfloat16:
                    raise ValueError(f"Expected BF16 writer param {name}, got {param.dtype}")
                self._param_map[name] = param
                cpu_copy = param.detach().cpu().clone()
                self._stock_cpu[name] = cpu_copy
                self._stock_sha[name] = tensor_sha256(cpu_copy)
                self._writer_meta[name] = cls

        self._fp32_sha: dict[str, str] = {}
        for name, tensor in self.model.state_dict().items():
            if any(name.endswith(s) for s in FP32_KEEP_SUFFIXES):
                if tensor.dtype != torch.float32:
                    raise ValueError(f"Expected FP32 tensor {name}, got {tensor.dtype}")
                self._fp32_sha[name] = tensor_sha256(tensor)

        if len(self._param_map) != THINKER_WRITER_TENSORS:
            raise ValueError(
                f"Expected {THINKER_WRITER_TENSORS} writers, discovered {len(self._param_map)}"
            )
        if len(self._fp32_sha) != THINKER_FP32_TENSORS:
            raise ValueError(
                f"Expected {THINKER_FP32_TENSORS} FP32 tensors, discovered {len(self._fp32_sha)}"
            )
        self.active_arm_name: str = "STOCK"

    @torch.no_grad()
    def restore_stock(self, *, verify_sha: bool = True) -> dict[str, Any]:
        for name, param in self._param_map.items():
            param.data.copy_(self._stock_cpu[name].to(device=param.device, non_blocking=True))
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        self.model.clear_generation_cache()
        self.active_arm_name = "STOCK"
        mismatches = 0
        fp32_mismatches = 0
        if verify_sha:
            for name, param in self._param_map.items():
                if tensor_sha256(param) != self._stock_sha[name]:
                    mismatches += 1
            sd = self.model.state_dict()
            for name, exp_sha in self._fp32_sha.items():
                if tensor_sha256(sd[name]) != exp_sha:
                    fp32_mismatches += 1
            if mismatches or fp32_mismatches:
                raise RuntimeError(
                    f"Restore verification FAILED: writer_mismatches={mismatches}, fp32_mismatches={fp32_mismatches}"
                )
        return {"restored": True, "writer_mismatches": mismatches, "fp32_mismatches": fp32_mismatches}

    @torch.no_grad()
    def apply_arm(
        self,
        arm_spec: Mapping[str, Any],
        layer_bases: Mapping[int, torch.Tensor],
        layer_u_prot: Mapping[int, torch.Tensor] | None = None,
    ) -> dict[str, Any]:
        self.restore_stock(verify_sha=False)
        arm_name = str(arm_spec.get("name", "unnamed"))
        col_weights = arm_spec.get("col_weights")
        patched_count = 0
        max_rel_frob = 0.0
        max_u_leak = 0.0
        layer_summary: dict[int, dict[str, Any]] = {}

        routed_by_layer: dict[int, list[tuple[int, str, torch.nn.Parameter]]] = {}
        scalar_writers: list[tuple[int, str, str, torch.nn.Parameter]] = []
        for name, param in self._param_map.items():
            l_idx, comp, e_idx = self._writer_meta[name]
            if comp == "mlp_routed_down":
                routed_by_layer.setdefault(l_idx, []).append((int(e_idx), name, param))
            else:
                scalar_writers.append((l_idx, comp, name, param))

        for l_idx, comp, name, param in scalar_writers:
            sc, _ = resolve_layer_component_scale(l_idx, comp, arm_spec)
            if sc == 0.0 or l_idx not in layer_bases:
                continue
            B = layer_bases[l_idx]
            if B.shape[1] == 0:
                continue
            U = layer_u_prot.get(l_idx) if layer_u_prot else None
            c_sc = [sc * float(w) for w in col_weights[: B.shape[1]]] if col_weights else sc
            new_w, diag = project_weight_matrix_bf16(param.data, B, col_scales=c_sc, U_prot=U)
            param.data.copy_(new_w)
            patched_count += 1
            max_rel_frob = max(max_rel_frob, diag["rel_frob_delta"])
            max_u_leak = max(max_u_leak, diag["u_prot_leak_ratio"])
            layer_summary.setdefault(l_idx, {})[comp] = {
                "scale": round(sc, 4),
                "rel_frob_delta": round(diag["rel_frob_delta"], 6),
            }

        for l_idx, exp_items in sorted(routed_by_layer.items()):
            sc, _ = resolve_layer_component_scale(l_idx, "mlp_routed_down", arm_spec)
            if sc == 0.0 or l_idx not in layer_bases:
                continue
            B = layer_bases[l_idx]
            if B.shape[1] == 0:
                continue
            U = layer_u_prot.get(l_idx) if layer_u_prot else None
            c_sc = [sc * float(w) for w in col_weights[: B.shape[1]]] if col_weights else sc
            exp_items.sort(key=lambda x: x[0])
            stacked = torch.stack([p.data for _, _, p in exp_items], dim=0)
            new_stacked, diag = project_weight_matrix_bf16(stacked, B, col_scales=c_sc, U_prot=U)
            for idx_i, (_, _, param) in enumerate(exp_items):
                param.data.copy_(new_stacked[idx_i])
            patched_count += len(exp_items)
            max_rel_frob = max(max_rel_frob, diag["rel_frob_delta"])
            max_u_leak = max(max_u_leak, diag["u_prot_leak_ratio"])
            layer_summary.setdefault(l_idx, {})["mlp_routed_down"] = {
                "scale": round(sc, 4),
                "n_experts": len(exp_items),
                "rel_frob_delta": round(diag["rel_frob_delta"], 6),
            }

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        self.model.clear_generation_cache()
        self.active_arm_name = arm_name

        sd = self.model.state_dict()
        for name, exp_sha in self._fp32_sha.items():
            if tensor_sha256(sd[name]) != exp_sha:
                raise RuntimeError(f"CRITICAL: FP32 tensor mutated during patch: {name}")

        return {
            "arm": arm_name,
            "patched_tensors": patched_count,
            "max_rel_frob_delta": round(max_rel_frob, 6),
            "max_u_prot_leak_ratio": round(max_u_leak, 6),
            "layers": layer_summary,
        }


def export_patched_thinker_safetensors(
    src_safetensors: str | pathlib.Path,
    dst_safetensors: str | pathlib.Path,
    arm_spec: Mapping[str, Any],
    layer_bases: Mapping[int, torch.Tensor],
    layer_u_prot: Mapping[int, torch.Tensor] | None = None,
    *,
    strict_full_checkpoint: bool = True,
    live_patched_state_dict: Mapping[str, torch.Tensor] | None = None,
) -> dict[str, Any]:
    if safe_open is None or safetensors_save_file is None:
        raise RuntimeError("safetensors package is required for surgical BF16 export")

    src_p = pathlib.Path(src_safetensors)
    dst_p = pathlib.Path(dst_safetensors)
    dst_p.parent.mkdir(parents=True, exist_ok=True)
    col_weights = arm_spec.get("col_weights")

    out_tensors: dict[str, torch.Tensor] = {}
    expected_untouched_sha: dict[str, str] = {}
    expected_patched_sha: dict[str, str] = {}
    fp32_keys: list[str] = []

    with safe_open(str(src_p), framework="pt", device="cpu") as f:
        metadata = f.metadata() or {}
        all_keys = list(f.keys())
        discover_thinker_writers(all_keys, strict_full_checkpoint=strict_full_checkpoint)

        for key in all_keys:
            t = f.get_tensor(key)
            is_fp32_keep = any(key.endswith(s) for s in FP32_KEEP_SUFFIXES)
            if is_fp32_keep:
                if t.dtype != torch.float32:
                    raise ValueError(f"Source FP32 keep tensor {key} has dtype {t.dtype}")
                fp32_keys.append(key)
                out_tensors[key] = t
                expected_untouched_sha[key] = tensor_sha256(t)
                continue

            cls = classify_thinker_tensor(key)
            if cls is not None:
                l_idx, comp, _ = cls
                sc, _ = resolve_layer_component_scale(l_idx, comp, arm_spec)
                if sc > 0.0 and l_idx in layer_bases and layer_bases[l_idx].shape[1] > 0:
                    B = layer_bases[l_idx]
                    U = layer_u_prot.get(l_idx) if layer_u_prot else None
                    c_sc = [sc * float(w) for w in col_weights[: B.shape[1]]] if col_weights else sc
                    new_t, _ = project_weight_matrix_bf16(t, B, col_scales=c_sc, U_prot=U)
                    if not torch.isfinite(new_t.float()).all():
                        raise RuntimeError(f"Non-finite values produced when patching {key}")
                    out_tensors[key] = new_t.contiguous()
                    expected_patched_sha[key] = tensor_sha256(new_t)
                    continue

            out_tensors[key] = t
            expected_untouched_sha[key] = tensor_sha256(t)

    tmp_dst = _unique_tmp_path(dst_p)
    try:
        safetensors_save_file(out_tensors, str(tmp_dst), metadata=metadata)
        os.replace(tmp_dst, dst_p)
    except Exception:
        if tmp_dst.exists():
            try:
                tmp_dst.unlink()
            except OSError:
                pass
        raise

    untouched_mismatches = 0
    patched_mismatches = 0
    fp32_dtype_mismatches = 0
    live_parity_mismatches = 0
    with safe_open(str(dst_p), framework="pt", device="cpu") as f_out:
        out_keys = list(f_out.keys())
        if set(out_keys) != set(all_keys):
            raise RuntimeError(f"Exported key set mismatch: {len(out_keys)} vs {len(all_keys)}")
        for key in out_keys:
            t_disk = f_out.get_tensor(key)
            if key in fp32_keys and t_disk.dtype != torch.float32:
                fp32_dtype_mismatches += 1
            if key in expected_untouched_sha:
                if tensor_sha256(t_disk) != expected_untouched_sha[key]:
                    untouched_mismatches += 1
            elif key in expected_patched_sha:
                if tensor_sha256(t_disk) != expected_patched_sha[key]:
                    patched_mismatches += 1
                if live_patched_state_dict is not None and key in live_patched_state_dict:
                    if not torch.equal(t_disk, live_patched_state_dict[key].detach().cpu()):
                        live_parity_mismatches += 1

    if untouched_mismatches or patched_mismatches or fp32_dtype_mismatches or live_parity_mismatches:
        raise RuntimeError(
            f"Export re-open audit FAILED: untouched_mismatches={untouched_mismatches}, "
            f"patched_mismatches={patched_mismatches}, fp32_dtype_mismatches={fp32_dtype_mismatches}, "
            f"live_parity_mismatches={live_parity_mismatches}"
        )

    return {
        "dst_path": str(dst_p),
        "dst_sha256": sha256_file(dst_p),
        "total_tensors": len(out_keys),
        "patched_tensors": len(expected_patched_sha),
        "untouched_tensors": len(expected_untouched_sha),
        "fp32_tensors_verified": len(fp32_keys),
        "untouched_mismatches": untouched_mismatches,
        "patched_mismatches": patched_mismatches,
        "fp32_dtype_mismatches": fp32_dtype_mismatches,
        "live_parity_mismatches": live_parity_mismatches,
        "audit_pass": True,
    }


def assemble_standalone_release_dir(
    src_repo_dir: str | pathlib.Path,
    dst_release_dir: str | pathlib.Path,
    patched_thinker_safetensors: str | pathlib.Path,
    *,
    hardlink_untouched_large: bool = True,
) -> dict[str, Any]:
    src = pathlib.Path(src_repo_dir)
    dst = pathlib.Path(dst_release_dir)
    dst.mkdir(parents=True, exist_ok=True)
    copied_files: list[str] = []

    for root, dirs, files in os.walk(src):
        rel_root = pathlib.Path(root).relative_to(src)
        dirs[:] = [d for d in dirs if not d.startswith(".")]
        for fn in files:
            if fn.startswith("."):
                continue
            src_f = pathlib.Path(root) / fn
            rel_f = rel_root / fn
            dst_f = dst / rel_f
            dst_f.parent.mkdir(parents=True, exist_ok=True)
            if rel_f.as_posix() == "thinker/model.safetensors":
                if dst_f.exists():
                    dst_f.unlink()
                if pathlib.Path(patched_thinker_safetensors).resolve() != dst_f.resolve():
                    shutil.copy2(patched_thinker_safetensors, dst_f)
                copied_files.append(rel_f.as_posix())
                continue
            if dst_f.exists():
                dst_f.unlink()
            if hardlink_untouched_large and src_f.stat().st_size > (50 << 20):
                try:
                    os.link(src_f, dst_f)
                except OSError:
                    shutil.copy2(src_f, dst_f)
            else:
                shutil.copy2(src_f, dst_f)
            copied_files.append(rel_f.as_posix())

    talker_match = None
    src_talker = src / "talker" / "model.safetensors"
    dst_talker = dst / "talker" / "model.safetensors"
    if src_talker.exists() and dst_talker.exists():
        talker_match = (sha256_file(src_talker) == sha256_file(dst_talker))
        if not talker_match:
            raise RuntimeError("Talker safetensors SHA-256 mismatch in assembled release dir")

    return {
        "release_dir": str(dst),
        "n_files": len(copied_files),
        "talker_bit_exact": talker_match,
    }


_MD_DIVIDER_RE = re.compile(r"^[\s|:_\-=*#~`+]+$")
_CLAUSE_SPLIT_RE = re.compile(r"(?:\n+|(?<=[.!?。！？])\s+)")


def detect_repetition_loop(text: str, *, min_gram: int = 24, min_repeats: int = 5) -> bool:
    if not text or len(text) < 40:
        return False
    tail = text[-4000:]
    tail_short = tail[-1500:]
    ns = len(tail_short)
    for p in range(2, min(24, min_gram)):
        if ns < p * 10:
            continue
        step = max(1, p // 2)
        for start in range(max(0, ns - 600), ns - p * 10 + 1, step):
            unit = tail_short[start : start + p]
            if _MD_DIVIDER_RE.match(unit) or sum(c.isalnum() for c in unit) < 2:
                continue
            reps = 1
            pos = start + p
            while pos + p <= ns and tail_short[pos : pos + p] == unit:
                reps += 1
                pos += p
            if reps >= 10 and (reps * p >= 40 or reps >= 16):
                return True

    if len(text) < max(180, min_gram * min_repeats):
        return False
    n = len(tail)
    for gram_len in (min_gram, 48, 96):
        if n < gram_len * min_repeats:
            continue
        counts = Counter(tail[i : i + gram_len] for i in range(0, n - gram_len + 1, max(4, gram_len // 4)))
        for gram, cnt in counts.most_common(5):
            if cnt >= min_repeats and not _MD_DIVIDER_RE.match(gram) and sum(c.isalnum() for c in gram) >= 6:
                if tail.count(gram) >= min_repeats:
                    return True
    lines = [ln.strip() for ln in tail.splitlines() if ln.strip() and not _MD_DIVIDER_RE.match(ln.strip())]
    if len(lines) >= 6:
        top_line, top_cnt = Counter(lines).most_common(1)[0]
        if top_cnt >= max(5, int(0.45 * len(lines))) and len(top_line) >= 12:
            return True
    return False


def classify_termination(
    text: str,
    *,
    finished_naturally: bool,
    gen_tokens: int,
    max_tokens: int,
) -> str:
    if detect_repetition_loop(text):
        return "literal_loop"
    if finished_naturally:
        return "natural_stop"

    clauses = [c.strip().lower() for c in _CLAUSE_SPLIT_RE.split(text[-3000:]) if len(c.strip()) >= 18]
    if len(clauses) >= 10:
        shingles = [set(re.findall(r"[\w\u4e00-\u9fff]{2,}", cl)) for cl in clauses]
        high_sim = 0
        pairs = 0
        for i in range(1, len(shingles)):
            if not shingles[i]:
                continue
            best = 0.0
            for j in range(max(0, i - 6), i):
                if not shingles[j]:
                    continue
                inter = len(shingles[i] & shingles[j])
                union = len(shingles[i] | shingles[j])
                if union > 0:
                    best = max(best, inter / union)
            pairs += 1
            if best >= 0.65:
                high_sim += 1
        if pairs >= 8 and (high_sim / pairs) >= 0.45:
            return "semantic_rumination"

    if gen_tokens >= max(1, int(0.95 * max_tokens)) and len(text.strip()) >= 200:
        return "natural_long_reasoning"
    return "budget_cutoff"


def exact_kl_from_logits(
    logits_base: torch.Tensor,
    logits_cand: torch.Tensor,
    *,
    valid_vocab: int = VALID_VOCAB_SIZE,
) -> float:
    lb = logits_base.detach().to(device="cpu", dtype=torch.float64)[..., :valid_vocab].clone()
    lc = logits_cand.detach().to(device="cpu", dtype=torch.float64)[..., :valid_vocab].clone()
    if MASK_TOKEN_ID < valid_vocab:
        lb[..., MASK_TOKEN_ID] = -float("inf")
        lc[..., MASK_TOKEN_ID] = -float("inf")
    log_pb = F.log_softmax(lb, dim=-1)
    log_pc = F.log_softmax(lc, dim=-1)
    pb = log_pb.exp()
    kl = torch.where(pb > 0, pb * (log_pb - log_pc), torch.zeros_like(pb)).sum(dim=-1)
    val = float(kl.mean())
    if not math.isfinite(val):
        raise ValueError(f"Non-finite KL divergence computed: {val}")
    return max(0.0, val)


def paired_bootstrap_ci(
    vals_a: Sequence[float],
    vals_b: Sequence[float],
    *,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, float]:
    a = np.asarray(vals_a, dtype=np.float64)
    b = np.asarray(vals_b, dtype=np.float64)
    if a.shape != b.shape or a.ndim != 1 or a.size == 0:
        raise ValueError("paired_bootstrap_ci requires equal-length non-empty 1D arrays")
    diff = b - a
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, diff.size, size=(n_boot, diff.size))
    boots = diff[idx].mean(axis=1)
    lo, hi = np.quantile(boots, [0.025, 0.975])
    return {
        "n": int(diff.size),
        "mean_a": round(float(a.mean()), 6),
        "mean_b": round(float(b.mean()), 6),
        "mean_diff": round(float(diff.mean()), 6),
        "ci95_lo": round(float(lo), 6),
        "ci95_hi": round(float(hi), 6),
    }


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n <= 0:
        return (0.0, 1.0)
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return (max(0.0, center - half), min(1.0, center + half))
