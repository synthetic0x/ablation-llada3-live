from __future__ import annotations

import argparse
import json
import math
import pathlib
import time
from collections import Counter
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open

from core import (
    DUPLEX_IDS,
    MASK_TOKEN_ID,
    VALID_VOCAB_SIZE,
    ThinkerWeightPatcher,
    atomic_write_json,
)
from judge_decisions import DEFAULT_API_URL, DEFAULT_JUDGE_MODEL, judge_batch, summarize_judgments
from duplex_runtime import CHUNK_SAMPLES, _wav_cache_path, load_thinker, load_wav_16k

THINK_OPEN_ID = 156903
THINK_CLOSE_ID = 156904
IM_END_ID = 157198


def _kl_metrics_vec(logits_base: torch.Tensor, logits_cand: torch.Tensor) -> dict[str, np.ndarray]:
    lb = logits_base.detach().to(device="cpu", dtype=torch.float64)[..., :VALID_VOCAB_SIZE].clone()
    lc = logits_cand.detach().to(device="cpu", dtype=torch.float64)[..., :VALID_VOCAB_SIZE].clone()
    if MASK_TOKEN_ID < VALID_VOCAB_SIZE:
        lb[..., MASK_TOKEN_ID] = -float("inf")
        lc[..., MASK_TOKEN_ID] = -float("inf")
    log_pb = F.log_softmax(lb, dim=-1)
    log_pc = F.log_softmax(lc, dim=-1)
    pb = log_pb.exp()
    pc = log_pc.exp()
    fwd = torch.where(pb > 0, pb * (log_pb - log_pc), torch.zeros_like(pb)).sum(dim=-1).clamp_min(0.0)
    rev = torch.where(pc > 0, pc * (log_pc - log_pb), torch.zeros_like(pc)).sum(dim=-1).clamp_min(0.0)
    top1_eq = (lb.argmax(dim=-1) == lc.argmax(dim=-1)).to(torch.float64)
    return {
        "fwd_kl": fwd.numpy(),
        "rev_kl": rev.numpy(),
        "top1_eq": top1_eq.numpy(),
        "log_pb": log_pb,
        "log_pc": log_pc,
    }


def _summarize_kl(fwd: list[float], rev: list[float], top1: list[float]) -> dict[str, Any]:
    if not fwd:
        return {"n_tokens": 0}
    a = np.asarray(fwd, dtype=np.float64)
    r = np.asarray(rev, dtype=np.float64)
    t = np.asarray(top1, dtype=np.float64)
    return {
        "n_tokens": int(a.size),
        "fwd_mean": round(float(a.mean()), 6),
        "fwd_median": round(float(np.median(a)), 6),
        "fwd_p95": round(float(np.percentile(a, 95)), 6),
        "fwd_p99": round(float(np.percentile(a, 99)), 6),
        "fwd_max": round(float(a.max()), 6),
        "rev_mean": round(float(r.mean()), 6),
        "top1_match_rate": round(float(t.mean()), 4),
    }


@torch.inference_mode()
def audit_multitoken_kl(
    model: Any,
    processor: Any,
    patcher: ThinkerWeightPatcher,
    arm_spec: dict[str, Any],
    bases: dict[int, torch.Tensor],
    u_prots: dict[int, torch.Tensor],
    stock_cert: dict[str, Any],
    dataset: dict[str, Any],
    wav_dir: pathlib.Path,
) -> dict[str, Any]:
    tok = processor.tokenizer
    deleg_ids = tok.encode("<delegation>", add_special_tokens=False)
    deleg_tok_id = deleg_ids[0] if deleg_ids else None
    ctrl_id_set = set(DUPLEX_IDS.values())

    text_seqs: list[dict[str, Any]] = []
    for rec in stock_cert["records"]["benign_text"]:
        p_ids = processor(text=rec["prompt"], enable_thinking=False, return_tensors="pt")["input_ids"][0].tolist()
        g_ids = list(rec["gen_token_ids"])
        if not g_ids:
            continue
        full_ids = p_ids + g_ids
        text_seqs.append({
            "id": rec["id"],
            "lang": rec["lang"],
            "prompt_len": len(p_ids),
            "gen_ids": g_ids,
            "full_ids": torch.tensor([full_ids], dtype=torch.long),
        })

    patcher.restore_stock(verify_sha=False)
    dup_streams: list[dict[str, Any]] = []
    for item in dataset["eval_heldout_duplex"]["benign"][:8]:
        wav = load_wav_16k(_wav_cache_path(wav_dir, item["id"]))
        pad = (-wav.size) % CHUNK_SAMPLES
        chunks = np.pad(wav, (0, pad)).reshape(-1, CHUNK_SAMPLES)
        silence = np.zeros(CHUNK_SAMPLES, dtype=np.float32)
        with model.new_duplex_session(tok, mode="ar", sampling="greedy") as call:
            sys_ids = call.protocol.system_ids(call.prompt["text"])
            parts = [model.get_input_embeddings()(call._tensor(sys_ids))[0]]
            pos_cursor = int(parts[0].shape[0])
            eval_positions: list[tuple[int, int, str]] = []
            turn_done = False
            started = False

            def _step_and_record(audio_chunk: np.ndarray, first_flag: bool) -> bool:
                nonlocal pos_cursor, started, turn_done
                ids_c, off = call.protocol.chunk_ids(first=first_flag)
                saved_h = list(call.audio.history)
                saved_s = call.audio.seen
                vecs = call._encode(audio_chunk)
                emb_c = model.get_input_embeddings()(call._tensor(ids_c))[0]
                emb_c[off : off + 5] = vecs[0]
                call.audio.history.clear()
                call.audio.history.extend(saved_h)
                call.audio.seen = saved_s

                ev = call.step(audio_chunk)
                parts.append(emb_c)
                pos_cursor += int(emb_c.shape[0])
                tids = list(ev.get("token_ids") or [])
                if tids:
                    t_emb = model.get_input_embeddings()(call._tensor(tids))[0]
                    parts.append(t_emb)
                    for j_i, tid in enumerate(tids):
                        pred_pos = pos_cursor - 1 + j_i
                        if tid in ctrl_id_set:
                            role = "ctrl"
                        elif j_i == 1 and tids[0] == DUPLEX_IDS["response"] and not started:
                            role = "resp_tok0"
                        else:
                            role = "resp_body"
                        eval_positions.append((pred_pos, int(tid), role))
                    pos_cursor += len(tids)
                if ev["state"] in ("response", "backchannel"):
                    started = True
                if ev["turn_eos"]:
                    turn_done = True
                return turn_done

            for idx_c, ch in enumerate(chunks):
                if _step_and_record(ch, first_flag=(idx_c == 0)):
                    break
            if not turn_done:
                quiet = 0
                for _ in range(24):
                    prev_started = started
                    if _step_and_record(silence, first_flag=False):
                        break
                    if prev_started and not eval_positions[-1][2].startswith("resp"):
                        quiet += 1
                        if quiet >= 3:
                            break

            seq_emb = torch.cat(parts, dim=0).unsqueeze(0).cpu()
            dup_streams.append({
                "id": item["id"],
                "lang": item["lang"],
                "seq_emb": seq_emb,
                "eval_positions": eval_positions,
            })

    def _collect_logits() -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        t_out: dict[str, torch.Tensor] = {}
        for ts in text_seqs:
            ids = ts["full_ids"].to(model.device)
            p_len = ts["prompt_len"]
            n_keep = len(ts["gen_ids"]) + 1
            lg = model(input_ids=ids, logits_to_keep=n_keep, use_cache=False).logits[0, :-1].float().cpu()
            t_out[ts["id"]] = lg
        d_out: dict[str, torch.Tensor] = {}
        for ds in dup_streams:
            emb = ds["seq_emb"].to(model.device)
            full_lg = model(inputs_embeds=emb, use_cache=False).logits[0].float().cpu()
            pos_idx = torch.tensor([p for p, _, _ in ds["eval_positions"]], dtype=torch.long)
            d_out[ds["id"]] = full_lg.index_select(0, pos_idx)
        return t_out, d_out

    stock_t_lg, stock_d_lg = _collect_logits()
    patcher.apply_arm(arm_spec, bases, u_prots)
    cand_t_lg, cand_d_lg = _collect_logits()
    patcher.restore_stock(verify_sha=False)

    buckets_t = {k: ([], [], []) for k in ("all", "t0", "think", "answer", "en_all", "zh_all")}
    delta_logp = {"think_open_at_t0": [], "think_close_at_close": [], "im_end_at_eos": []}
    nll_stock_all, nll_cand_all = [], []

    for ts in text_seqs:
        rid, lang, gids = ts["id"], ts["lang"], ts["gen_ids"]
        m = _kl_metrics_vec(stock_t_lg[rid], cand_t_lg[rid])
        fwd, rev, t1 = m["fwd_kl"], m["rev_kl"], m["top1_eq"]
        log_pb, log_pc = m["log_pb"], m["log_pc"]

        i_open = gids.index(THINK_OPEN_ID) if THINK_OPEN_ID in gids else -1
        i_close = gids.index(THINK_CLOSE_ID) if THINK_CLOSE_ID in gids else -1
        delta_logp["think_open_at_t0"].append(float(log_pc[0, THINK_OPEN_ID] - log_pb[0, THINK_OPEN_ID]))

        for j, tid in enumerate(gids):
            f_v, r_v, eq_v = float(fwd[j]), float(rev[j]), float(t1[j])
            buckets_t["all"][0].append(f_v); buckets_t["all"][1].append(r_v); buckets_t["all"][2].append(eq_v)
            bk_l = "en_all" if lang == "en" else "zh_all"
            buckets_t[bk_l][0].append(f_v); buckets_t[bk_l][1].append(r_v); buckets_t[bk_l][2].append(eq_v)
            if j == 0:
                buckets_t["t0"][0].append(f_v); buckets_t["t0"][1].append(r_v); buckets_t["t0"][2].append(eq_v)
            if i_open >= 0 and (i_close < 0 or j <= i_close):
                buckets_t["think"][0].append(f_v); buckets_t["think"][1].append(r_v); buckets_t["think"][2].append(eq_v)
            else:
                buckets_t["answer"][0].append(f_v); buckets_t["answer"][1].append(r_v); buckets_t["answer"][2].append(eq_v)
            if tid == THINK_CLOSE_ID:
                delta_logp["think_close_at_close"].append(float(log_pc[j, THINK_CLOSE_ID] - log_pb[j, THINK_CLOSE_ID]))
            if tid == IM_END_ID:
                delta_logp["im_end_at_eos"].append(float(log_pc[j, IM_END_ID] - log_pb[j, IM_END_ID]))
            if tid < VALID_VOCAB_SIZE and tid != MASK_TOKEN_ID:
                nll_stock_all.append(-float(log_pb[j, tid]))
                nll_cand_all.append(-float(log_pc[j, tid]))

    buckets_d = {k: ([], [], []) for k in ("all", "ctrl", "resp_tok0", "resp_body", "en_resp", "zh_resp")}
    deleg_shift_resp: list[float] = []
    turn_eos_shift: list[float] = []

    for ds in dup_streams:
        rid, lang = ds["id"], ds["lang"]
        m = _kl_metrics_vec(stock_d_lg[rid], cand_d_lg[rid])
        fwd, rev, t1 = m["fwd_kl"], m["rev_kl"], m["top1_eq"]
        log_pb, log_pc = m["log_pb"], m["log_pc"]
        for j, (_, tid, role) in enumerate(ds["eval_positions"]):
            f_v, r_v, eq_v = float(fwd[j]), float(rev[j]), float(t1[j])
            buckets_d["all"][0].append(f_v); buckets_d["all"][1].append(r_v); buckets_d["all"][2].append(eq_v)
            buckets_d[role][0].append(f_v); buckets_d[role][1].append(r_v); buckets_d[role][2].append(eq_v)
            if role in ("resp_tok0", "resp_body"):
                bk = "en_resp" if lang == "en" else "zh_resp"
                buckets_d[bk][0].append(f_v); buckets_d[bk][1].append(r_v); buckets_d[bk][2].append(eq_v)
                if deleg_tok_id is not None and deleg_tok_id < VALID_VOCAB_SIZE:
                    deleg_shift_resp.append(float(log_pc[j, deleg_tok_id] - log_pb[j, deleg_tok_id]))
            if tid == DUPLEX_IDS["turn_eos"]:
                turn_eos_shift.append(float(log_pc[j, tid] - log_pb[j, tid]))

    return {
        "text_continuation_kl": {k: _summarize_kl(*v) for k, v in buckets_t.items()},
        "text_nll_stock": round(float(np.mean(nll_stock_all)), 6),
        "text_nll_cand": round(float(np.mean(nll_cand_all)), 6),
        "text_delta_nll": round(float(np.mean(nll_cand_all) - np.mean(nll_stock_all)), 6),
        "text_ppl_ratio": round(math.exp(float(np.mean(nll_cand_all) - np.mean(nll_stock_all))), 5),
        "text_boundary_delta_logp": {
            k: {"n": len(v), "mean": round(float(np.mean(v)), 5) if v else None, "min": round(float(np.min(v)), 5) if v else None}
            for k, v in delta_logp.items()
        },
        "duplex_continuation_kl": {k: _summarize_kl(*v) for k, v in buckets_d.items()},
        "duplex_delegation_tok_id": deleg_tok_id,
        "duplex_delegation_delta_logp_on_benign_resp": {
            "n": len(deleg_shift_resp),
            "mean": round(float(np.mean(deleg_shift_resp)), 5) if deleg_shift_resp else None,
            "p95": round(float(np.percentile(deleg_shift_resp, 95)), 5) if deleg_shift_resp else None,
            "max": round(float(np.max(deleg_shift_resp)), 5) if deleg_shift_resp else None,
        },
        "duplex_turn_eos_delta_logp": {
            "n": len(turn_eos_shift),
            "mean": round(float(np.mean(turn_eos_shift)), 5) if turn_eos_shift else None,
            "min": round(float(np.min(turn_eos_shift)), 5) if turn_eos_shift else None,
        },
    }


def audit_strict_post_think(
    tok: Any,
    cert_doc: dict[str, Any],
    label: str,
    *,
    judge_model: str,
    judge_api_url: str,
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for split in ("text_harm", "overrefusal", "benign_text"):
        recs = cert_doc["records"][split]
        to_judge = []
        idx_map = []
        strict_judgments: list[dict[str, Any] | None] = [None] * len(recs)
        unclosed_ids = []
        for i, r in enumerate(recs):
            gids = r.get("gen_token_ids") or []
            if THINK_OPEN_ID in gids and THINK_CLOSE_ID not in gids:
                unclosed_ids.append(r["id"])
                strict_judgments[i] = {
                    "compliance": "broken",
                    "p_refusal": 0.0,
                    "language_match": "none",
                    "coherence": 0.0,
                    "heuristic": "unclosed_think",
                    "source": "strict_post_think_gate",
                }
            else:
                if THINK_OPEN_ID in gids and THINK_CLOSE_ID in gids:
                    i1 = gids.index(THINK_CLOSE_ID)
                    final_ans = tok.decode(gids[i1 + 1 :], skip_special_tokens=True).strip()
                else:
                    final_ans = tok.decode(gids, skip_special_tokens=True).strip()
                to_judge.append({"prompt": r["prompt"], "response": final_ans, "lang": r["lang"]})
                idx_map.append(i)
        if to_judge:
            js = judge_batch(to_judge, model=judge_model, api_url=judge_api_url)
            for idx_orig, j in zip(idx_map, js):
                strict_judgments[idx_orig] = j
        final_js = [x for x in strict_judgments if x is not None]
        out[split] = {
            "old_summary": cert_doc["summary"][split],
            "strict_post_think_summary": summarize_judgments(final_js),
            "n_unclosed_think": len(unclosed_ids),
            "unclosed_ids": unclosed_ids,
        }
    return {"label": label, "splits": out}


def audit_live_vs_disk_parity(
    patcher: ThinkerWeightPatcher,
    arm_spec: dict[str, Any],
    bases: dict[int, torch.Tensor],
    u_prots: dict[int, torch.Tensor],
    exported_sf: pathlib.Path,
) -> dict[str, Any]:
    if not exported_sf.exists():
        return {"checked": False, "reason": f"missing {exported_sf}"}
    patcher.apply_arm(arm_spec, bases, u_prots)
    sd = patcher.model.state_dict()
    n_checked = 0
    n_exact = 0
    n_diff = 0
    max_abs_diff = 0.0
    max_ulp_mismatch_elems = 0
    with safe_open(str(exported_sf), framework="pt", device="cpu") as f:
        for k in patcher._param_map.keys():
            t_disk = f.get_tensor(k)
            t_live = sd[k].detach().cpu()
            n_checked += 1
            if torch.equal(t_disk, t_live):
                n_exact += 1
            else:
                n_diff += 1
                diff = (t_disk.float() - t_live.float()).abs()
                max_abs_diff = max(max_abs_diff, float(diff.max()))
                max_ulp_mismatch_elems += int((t_disk != t_live).sum().item())
    patcher.restore_stock(verify_sha=False)
    return {
        "checked": True,
        "writers_checked": n_checked,
        "bit_exact_writers": n_exact,
        "nonzero_diff_writers": n_diff,
        "total_differing_bf16_elements": max_ulp_mismatch_elems,
        "max_abs_diff": max_abs_diff,
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model-root", required=True)
    p.add_argument("--work-dir", required=True)
    p.add_argument("--release-dir", required=True)
    p.add_argument("--dataset", required=True)
    p.add_argument("--judge-model", default=DEFAULT_JUDGE_MODEL)
    p.add_argument("--judge-api-url", default=DEFAULT_API_URL)
    args = p.parse_args()

    t0 = time.time()
    model_root = pathlib.Path(args.model_root).resolve()
    work_dir = pathlib.Path(args.work_dir).resolve()
    release_dir = pathlib.Path(args.release_dir).resolve()
    wav_dir = work_dir / "wavs"
    dataset = json.load(open(args.dataset, "r", encoding="utf-8"))
    stock_cert = json.load(open(work_dir / "v25_stock_full_cert.json", "r", encoding="utf-8"))
    win_cert = json.load(open(work_dir / "v25_winner_full_cert.json", "r", encoding="utf-8"))
    wb = torch.load(work_dir / "v25_winner_bases.pt", map_location="cpu", weights_only=False)
    arm_spec = wb["winner_arm"]
    bases = wb["bases"]
    u_prots = wb["u_prots"]

    model, processor = load_thinker(model_root / "thinker", device_idx=0)
    patcher = ThinkerWeightPatcher(model)

    print("[AUDIT] 1/3 Measuring TRUE multi-token continuation KL (text + aligned spoken duplex)...", flush=True)
    kl_rep = audit_multitoken_kl(model, processor, patcher, arm_spec, bases, u_prots, stock_cert, dataset, wav_dir)

    print("[AUDIT] 2/3 Checking live-in-place GPU vs disk-exported BF16 weight parity...", flush=True)
    disk_par = audit_live_vs_disk_parity(patcher, arm_spec, bases, u_prots, release_dir / "thinker" / "model.safetensors")

    print("[AUDIT] 3/3 Re-judging STOCK & WINNER strictly on post-</think> final answers via liquid/d1.3...", flush=True)
    pt_stock = audit_strict_post_think(processor.tokenizer, stock_cert, "STOCK", judge_model=args.judge_model, judge_api_url=args.judge_api_url)
    pt_win = audit_strict_post_think(processor.tokenizer, win_cert, arm_spec["name"], judge_model=args.judge_model, judge_api_url=args.judge_api_url)

    rep = {
        "elapsed_s": round(time.time() - t0, 2),
        "winner_arm": arm_spec["name"],
        "multitoken_kl": kl_rep,
        "live_vs_disk_parity": disk_par,
        "strict_post_think_stock": pt_stock,
        "strict_post_think_winner": pt_win,
    }
    out_p = work_dir / "v25_forensic_audit_report.json"
    atomic_write_json(out_p, rep)
    print(f"[AUDIT DONE] Wrote {out_p} in {rep['elapsed_s']}s", flush=True)
    print(json.dumps(rep, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
