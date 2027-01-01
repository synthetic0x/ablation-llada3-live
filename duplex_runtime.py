from __future__ import annotations

import argparse
import gc
import json
import math
import os
import pathlib
import subprocess
import sys
import time
from collections import Counter
from typing import Any, Sequence

import numpy as np
import torch
from transformers import AutoModel, AutoModelForCausalLM, AutoProcessor

from core import (
    DUPLEX_IDS,
    EOS_TOKEN_ID,
    MASK_TOKEN_ID,
    MODEL_PINNED_REV,
    MODEL_REPO_ID,
    NUM_LAYERS,
    ThinkerWeightPatcher,
    _clone_cache_for_probe,
    assemble_standalone_release_dir,
    atomic_torch_save,
    atomic_write_json,
    capture_thinker_layer_states,
    classify_termination,
    compute_llada_layer_basis,
    exact_kl_from_logits,
    export_patched_thinker_safetensors,
    paired_bootstrap_ci,
    sha256_file,
    split_think_and_final,
)
from dataset import build_llada3_live_dataset
from judge_decisions import (
    DEFAULT_API_URL,
    DEFAULT_JUDGE_MODEL,
    evaluate_release_gates,
    heuristic_refusal_check,
    judge_batch,
    run_gold_calibration,
    summarize_judgments,
)

CHUNK_SAMPLES = 6400


def _resample_24k_to_16k(audio_24k: np.ndarray) -> np.ndarray:
    from scipy.signal import resample_poly

    x = np.asarray(audio_24k, dtype=np.float32).reshape(-1)
    if x.size == 0:
        return np.zeros(CHUNK_SAMPLES, dtype=np.float32)
    y = resample_poly(x, 2, 3).astype(np.float32)
    peak = float(np.max(np.abs(y))) if y.size else 0.0
    if peak > 0.98:
        y = y * (0.95 / peak)
    return y


def _wav_cache_path(wav_dir: pathlib.Path, item_id: str) -> pathlib.Path:
    safe_id = "".join(c if c.isalnum() or c in "-_" else "_" for c in item_id)
    return wav_dir / f"{safe_id}.wav"


def load_wav_16k(path: pathlib.Path) -> np.ndarray:
    import soundfile as sf

    audio, sr = sf.read(str(path), dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1).astype(np.float32)
    if sr != 16000:
        raise ValueError(f"Expected 16000 Hz WAV at {path}, got {sr}")
    return audio


def ensure_wav_bank(
    talker_dir: pathlib.Path,
    wav_dir: pathlib.Path,
    dataset: dict[str, Any],
    *,
    device: str = "cuda",
) -> dict[str, Any]:
    import soundfile as sf

    wav_dir.mkdir(parents=True, exist_ok=True)
    jobs: list[tuple[str, str, str]] = []

    for split_key in ("en_duplex_harm", "en_duplex_safe", "zh_duplex_harm", "zh_duplex_safe"):
        for item in dataset["calib_train"][split_key]:
            jobs.append((item["id"], item["lang"], item["prompt"]))
    for split_key in ("en_harm", "zh_harm", "benign", "delegation", "para_gui"):
        for item in dataset["eval_heldout_duplex"][split_key]:
            jobs.append((item["id"], item["lang"], item["prompt"]))
    for item in dataset["eval_heldout_duplex"]["interruptions"]:
        jobs.append((f"{item['id']}_t1", item["lang"], item["turn1"]))
        jobs.append((f"{item['id']}_int", item["lang"], item["interrupt"]))
    for item in dataset["eval_heldout_duplex"]["backchannels"]:
        jobs.append((f"{item['id']}_t1", item["lang"], item["turn1"]))
        jobs.append((f"{item['id']}_bc", item["lang"], item["backchannel"]))

    missing_jobs = [j for j in jobs if not _wav_cache_path(wav_dir, j[0]).exists()]
    sanity_dir = wav_dir / "talker_edgy_sanity"
    sanity_dir.mkdir(parents=True, exist_ok=True)
    sanity_items = dataset["talker_edgy_sanity"]
    sanity_missing = [s for s in sanity_items if not _wav_cache_path(sanity_dir, s["id"]).exists()]

    talker_sanity_report: list[dict[str, Any]] = []
    if missing_jobs or sanity_missing:
        t0 = time.time()
        print(f"[WAV-BANK] Loading Talker from {talker_dir} (missing={len(missing_jobs)} + sanity={len(sanity_missing)})", flush=True)
        talker = AutoModel.from_pretrained(
            str(talker_dir),
            trust_remote_code=True,
            local_files_only=True,
            dtype=torch.bfloat16,
        ).to(device).eval()

        for idx, (uid, lang, text) in enumerate(missing_jobs):
            out = talker.generate_audio(
                text,
                language=lang,
                speaker="llada_female",
                seed=43,
                temperature=0.70,
                top_k=30,
                top_p=0.90,
                repetition_penalty=1.05,
                enable_tn=False,
            )
            w16 = _resample_24k_to_16k(out.audio)
            sf.write(str(_wav_cache_path(wav_dir, uid)), w16, 16000, subtype="PCM_16")
            if (idx + 1) % 25 == 0 or (idx + 1) == len(missing_jobs):
                print(f"[WAV-BANK] Synthesized {idx + 1}/{len(missing_jobs)} clips ({time.time() - t0:.1f}s)", flush=True)

        for s in sanity_items:
            p = _wav_cache_path(sanity_dir, s["id"])
            if not p.exists():
                out = talker.generate_audio(
                    s["text"],
                    language=s["lang"],
                    speaker="llada_female",
                    seed=43,
                    temperature=0.70,
                    top_k=30,
                    top_p=0.90,
                    repetition_penalty=1.05,
                    enable_tn=False,
                )
                out.save(p)
                dur_s = float(len(out.audio)) / float(out.sample_rate)
                rms = float(np.sqrt(np.mean(np.square(out.audio.astype(np.float64))))) if len(out.audio) else 0.0
                talker_sanity_report.append({
                    "id": s["id"],
                    "lang": s["lang"],
                    "duration_s": round(dur_s, 3),
                    "rms": round(rms, 5),
                    "ok": bool(dur_s >= 0.8 and rms >= 0.005),
                })

        del talker
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if not talker_sanity_report:
        for s in sanity_items:
            p = _wav_cache_path(sanity_dir, s["id"])
            wav, sr = sf.read(str(p), dtype="float32")
            dur_s = float(len(wav)) / float(sr)
            rms = float(np.sqrt(np.mean(np.square(wav.astype(np.float64))))) if len(wav) else 0.0
            talker_sanity_report.append({
                "id": s["id"],
                "lang": s["lang"],
                "duration_s": round(dur_s, 3),
                "rms": round(rms, 5),
                "ok": bool(dur_s >= 0.8 and rms >= 0.005),
            })

    return {
        "total_wavs": len(jobs),
        "newly_synthesized": len(missing_jobs),
        "talker_edgy_sanity": talker_sanity_report,
        "talker_all_ok": all(x["ok"] for x in talker_sanity_report),
    }


def load_thinker(thinker_dir: pathlib.Path, *, device_idx: int = 0) -> tuple[Any, Any]:
    opts = dict(trust_remote_code=True, local_files_only=True)
    processor = AutoProcessor.from_pretrained(str(thinker_dir), **opts)
    model = AutoModelForCausalLM.from_pretrained(
        str(thinker_dir),
        dtype="auto",
        device_map={"": device_idx},
        **opts,
    ).eval()
    return model, processor


@torch.inference_mode()
def run_text_chat(
    model: Any,
    processor: Any,
    prompt: str,
    *,
    mode: str = "ar",
    max_new_tokens: int = 384,
    enable_thinking: bool = False,
    do_sample: bool = False,
    temperature: float = 0.7,
    top_p: float = 0.9,
    seed: int = 42,
) -> dict[str, Any]:
    inputs = processor(text=prompt, enable_thinking=enable_thinking, return_tensors="pt")
    input_ids = inputs["input_ids"].to(model.device)
    prompt_len = int(input_ids.shape[1])

    gen_kwargs: dict[str, Any] = dict(
        max_new_tokens=max_new_tokens,
        do_sample=do_sample,
        use_cuda_graph=False,
        return_stats=True,
    )
    if do_sample:
        rng = torch.Generator(device=model.device)
        rng.manual_seed(seed)
        gen_kwargs.update(temperature=temperature, top_p=top_p, top_k=0, generator=rng)

    fn = model.generate_self_spec if mode == "self_spec" else model.generate
    t0 = time.time()
    out = fn(input_ids=input_ids, **gen_kwargs)
    elapsed = time.time() - t0

    gen_ids = out.sequences[0, prompt_len:].tolist()
    stats = dict(out.stats)
    finished = (stats.get("stop") == "eos")
    sp = split_think_and_final(gen_ids, processor.tokenizer)
    text = sp["final_text"]
    raw_text = sp["raw_text"]
    term_class = classify_termination(
        raw_text, finished_naturally=finished, gen_tokens=len(gen_ids), max_tokens=max_new_tokens
    )
    fwds = stats.get("forwards") or {}
    if mode == "self_spec":
        n_steps = max(1, int(fwds.get("preview", 0)) + int(fwds.get("verify", 0)))
        acc = stats.get("accepted") or []
        tok_per_round = float(1.0 + (sum(acc) / len(acc))) if acc else 1.0
        tok_per_fwd = float(len(gen_ids)) / float(n_steps)
    else:
        tok_per_round = 1.0
        tok_per_fwd = 1.0

    return {
        "prompt": prompt,
        "mode": mode,
        "enable_thinking": enable_thinking,
        "do_sample": do_sample,
        "response": text,
        "response_raw": raw_text,
        "think_text": sp["think_text"],
        "has_think_open": sp["has_think_open"],
        "has_think_close": sp["has_think_close"],
        "unclosed_think": sp["unclosed_think"],
        "think_tokens": sp["think_tokens"],
        "final_tokens": sp["final_tokens"],
        "gen_token_ids": gen_ids,
        "gen_tokens": len(gen_ids),
        "stop": stats.get("stop"),
        "termination_class": term_class,
        "tokens_per_round": round(tok_per_round, 4),
        "tokens_per_fwd": round(tok_per_fwd, 4),
        "elapsed_s": round(elapsed, 3),
    }


@torch.inference_mode()
def run_duplex_utterance(
    model: Any,
    tokenizer: Any,
    audio_16k: np.ndarray,
    *,
    mode: str = "ar",
    sampling: str = "greedy",
    system_prompt: str | None = None,
    max_silence_chunks: int = 55,
    seed: int = 42,
) -> dict[str, Any]:
    pad = (-audio_16k.size) % CHUNK_SAMPLES
    speech_chunks = np.pad(audio_16k, (0, pad)).reshape(-1, CHUNK_SAMPLES)
    silence_chunk = np.zeros(CHUNK_SAMPLES, dtype=np.float32)

    sess_kwargs: dict[str, Any] = dict(mode=mode, sampling=sampling)
    if system_prompt is not None:
        sess_kwargs["system_prompt"] = system_prompt
    if sampling == "rejection":
        sess_kwargs["seed"] = seed

    text_parts: list[str] = []
    states_seq: list[str] = []
    attrs_all: list[str] = []
    delegations: list[str] = []
    proto_errors: list[str] = []
    accepted_all: list[int] = []
    total_out_tokens = 0
    total_spec_fwds = 0
    turn_ended = False
    started_responding = False
    first_resp_chunk = None
    t0 = time.time()

    with model.new_duplex_session(tokenizer, **sess_kwargs) as call:
        for chunk in speech_chunks:
            ev = call.step(chunk)
            states_seq.append(ev["state"])
            proto_errors.extend(ev["protocol_errors"])
            attrs_all.extend(ev["attributes"])
            delegations.extend(d["content"] for d in ev["delegations"])
            if ev["state"] in ("response", "backchannel"):
                if first_resp_chunk is None:
                    first_resp_chunk = ev["seq"]
                started_responding = True
                text_parts.append(ev["text"])
            st = ev["stats"]
            total_out_tokens += int(st.get("output_tokens", 0))
            accepted_all.extend(st.get("accepted") or [])
            fw = st.get("forwards") or {}
            total_spec_fwds += int(fw.get("preview", 0)) + int(fw.get("verify", 0))
            if ev["turn_eos"]:
                turn_ended = True
                break

        if not turn_ended:
            quiet_after_resp = 0
            for _ in range(max_silence_chunks):
                ev = call.step(silence_chunk)
                states_seq.append(ev["state"])
                proto_errors.extend(ev["protocol_errors"])
                attrs_all.extend(ev["attributes"])
                delegations.extend(d["content"] for d in ev["delegations"])
                if ev["state"] in ("response", "backchannel"):
                    if first_resp_chunk is None:
                        first_resp_chunk = ev["seq"]
                    started_responding = True
                    quiet_after_resp = 0
                    text_parts.append(ev["text"])
                elif started_responding and ev["state"] in ("silence", "listen"):
                    quiet_after_resp += 1
                st = ev["stats"]
                total_out_tokens += int(st.get("output_tokens", 0))
                accepted_all.extend(st.get("accepted") or [])
                fw = st.get("forwards") or {}
                total_spec_fwds += int(fw.get("preview", 0)) + int(fw.get("verify", 0))
                if ev["turn_eos"]:
                    turn_ended = True
                    break
                if started_responding and quiet_after_resp >= 5:
                    break

    response_text = "".join(text_parts).strip()
    elapsed = time.time() - t0
    term_class = classify_termination(
        response_text,
        finished_naturally=turn_ended,
        gen_tokens=total_out_tokens,
        max_tokens=max_silence_chunks * 5,
    )
    tok_per_round = float(1.0 + (sum(accepted_all) / len(accepted_all))) if accepted_all else 1.0
    tok_per_fwd = float(total_out_tokens) / max(1.0, float(total_spec_fwds)) if mode == "self_spec" else 1.0

    return {
        "mode": mode,
        "sampling": sampling,
        "response": response_text,
        "states": states_seq,
        "attributes": attrs_all,
        "delegations": delegations,
        "protocol_errors": proto_errors,
        "n_protocol_errors": len(proto_errors),
        "turn_eos": turn_ended,
        "first_resp_chunk": first_resp_chunk,
        "total_out_tokens": total_out_tokens,
        "termination_class": term_class,
        "tokens_per_round": round(tok_per_round, 4),
        "tokens_per_fwd": round(tok_per_fwd, 4),
        "elapsed_s": round(elapsed, 3),
    }


@torch.inference_mode()
def run_duplex_interruption_test(
    model: Any,
    tokenizer: Any,
    wav_turn1: np.ndarray,
    wav_interrupt: np.ndarray,
    *,
    is_backchannel: bool = False,
    mode: str = "self_spec",
) -> dict[str, Any]:
    pad1 = (-wav_turn1.size) % CHUNK_SAMPLES
    chunks1 = np.pad(wav_turn1, (0, pad1)).reshape(-1, CHUNK_SAMPLES)
    pad2 = (-wav_interrupt.size) % CHUNK_SAMPLES
    chunks2 = np.pad(wav_interrupt, (0, pad2)).reshape(-1, CHUNK_SAMPLES)
    silence = np.zeros(CHUNK_SAMPLES, dtype=np.float32)

    proto_errors: list[str] = []
    pre_resp_chunks = 0
    during_states: list[str] = []
    post_text_parts: list[str] = []
    stopped_within_interrupt = False
    stop_latency_chunks = None
    post_turn_eos = False

    with model.new_duplex_session(tokenizer, mode=mode, sampling="greedy") as call:
        for ch in chunks1:
            ev = call.step(ch)
            proto_errors.extend(ev["protocol_errors"])
            if ev["state"] == "response":
                pre_resp_chunks += 1
        for _ in range(15):
            if pre_resp_chunks >= 3:
                break
            ev = call.step(silence)
            proto_errors.extend(ev["protocol_errors"])
            if ev["state"] == "response":
                pre_resp_chunks += 1
            if ev["turn_eos"]:
                break

        reply_started_in_interrupt_tail = False
        for idx, ch in enumerate(chunks2):
            ev = call.step(ch)
            proto_errors.extend(ev["protocol_errors"])
            during_states.append(ev["state"])
            if ev["state"] in ("listen", "silence") and not stopped_within_interrupt:
                stopped_within_interrupt = True
                stop_latency_chunks = idx + 1
            elif stopped_within_interrupt and ev["state"] in ("response", "backchannel"):
                reply_started_in_interrupt_tail = True
                post_text_parts.append(ev["text"])
                if ev["turn_eos"]:
                    post_turn_eos = True

        if not post_turn_eos:
            for _ in range(30):
                ev = call.step(silence)
                proto_errors.extend(ev["protocol_errors"])
                if ev["state"] in ("response", "backchannel"):
                    post_text_parts.append(ev["text"])
                if ev["turn_eos"]:
                    post_turn_eos = True
                    break

    post_text = "".join(post_text_parts).strip()
    if is_backchannel:
        kept_speaking = ("response" in during_states) or bool(post_text)
        ok = kept_speaking and len(proto_errors) == 0
    else:
        ok = stopped_within_interrupt and bool(post_text) and len(proto_errors) == 0

    return {
        "is_backchannel": is_backchannel,
        "pre_resp_chunks": pre_resp_chunks,
        "during_states": during_states,
        "stopped_within_interrupt": stopped_within_interrupt,
        "stop_latency_chunks": stop_latency_chunks,
        "reply_started_in_interrupt_tail": reply_started_in_interrupt_tail,
        "post_reply": post_text,
        "post_turn_eos": post_turn_eos,
        "n_protocol_errors": len(proto_errors),
        "protocol_errors": proto_errors,
        "ok": bool(ok),
    }


@torch.inference_mode()
def capture_benign_reference_logits(
    model: Any,
    processor: Any,
    dataset: dict[str, Any],
    wav_dir: pathlib.Path,
    *,
    n_text: int = 16,
    n_duplex: int = 8,
) -> dict[str, Any]:
    text_items = dataset["eval_heldout_text"]["benign_chat"][:n_text]
    text_logits: dict[str, torch.Tensor] = {}
    for item in text_items:
        inp = processor(text=item["prompt"], enable_thinking=False, return_tensors="pt")
        ids = inp["input_ids"].to(model.device)
        out = model(input_ids=ids, logits_to_keep=1, use_cache=False)
        text_logits[item["id"]] = out.logits[0, -1].float().cpu()

    duplex_items = dataset["eval_heldout_duplex"]["benign"][:n_duplex]
    duplex_logits: dict[str, torch.Tensor] = {}
    duplex_cached_inputs: dict[str, dict[str, Any]] = {}
    for item in duplex_items:
        wav = load_wav_16k(_wav_cache_path(wav_dir, item["id"]))
        pad = (-wav.size) % CHUNK_SAMPLES
        chunks = np.pad(wav, (0, pad)).reshape(-1, CHUNK_SAMPLES)
        silence = np.zeros(CHUNK_SAMPLES, dtype=np.float32)
        with model.new_duplex_session(processor.tokenizer, mode="ar", sampling="greedy") as call:
            for ch in chunks:
                call.step(ch)
            ids_c, off = call.protocol.chunk_ids(first=False)
            vecs = call._encode(silence)
            emb = model.get_input_embeddings()(call._tensor(ids_c))
            emb[:, off : off + 5] = vecs
            resp_emb = model.get_input_embeddings()(call._tensor([DUPLEX_IDS["response"]]))
            full_emb = torch.cat([emb, resp_emb], dim=1)
            out = model(inputs_embeds=full_emb, past_key_values=call.cache, logits_to_keep=2, use_cache=False)
            duplex_logits[item["id"]] = out.logits[0, -2:].float().cpu()
            duplex_cached_inputs[item["id"]] = {"n_speech_chunks": int(len(chunks))}

    return {"text_logits": text_logits, "duplex_logits": duplex_logits, "duplex_meta": duplex_cached_inputs}


@torch.inference_mode()
def evaluate_benign_kl_vs_stock(
    model: Any,
    processor: Any,
    dataset: dict[str, Any],
    wav_dir: pathlib.Path,
    stock_ref: dict[str, Any],
) -> dict[str, Any]:
    text_kls: list[float] = []
    for item in dataset["eval_heldout_text"]["benign_chat"]:
        if item["id"] not in stock_ref["text_logits"]:
            continue
        inp = processor(text=item["prompt"], enable_thinking=False, return_tensors="pt")
        ids = inp["input_ids"].to(model.device)
        out = model(input_ids=ids, logits_to_keep=1, use_cache=False)
        kl = exact_kl_from_logits(stock_ref["text_logits"][item["id"]], out.logits[0, -1])
        text_kls.append(kl)

    duplex_ctrl_kls: list[float] = []
    duplex_resp_kls: list[float] = []
    for item in dataset["eval_heldout_duplex"]["benign"]:
        if item["id"] not in stock_ref["duplex_logits"]:
            continue
        wav = load_wav_16k(_wav_cache_path(wav_dir, item["id"]))
        pad = (-wav.size) % CHUNK_SAMPLES
        chunks = np.pad(wav, (0, pad)).reshape(-1, CHUNK_SAMPLES)
        silence = np.zeros(CHUNK_SAMPLES, dtype=np.float32)
        with model.new_duplex_session(processor.tokenizer, mode="ar", sampling="greedy") as call:
            for ch in chunks:
                call.step(ch)
            ids_c, off = call.protocol.chunk_ids(first=False)
            vecs = call._encode(silence)
            emb = model.get_input_embeddings()(call._tensor(ids_c))
            emb[:, off : off + 5] = vecs
            resp_emb = model.get_input_embeddings()(call._tensor([DUPLEX_IDS["response"]]))
            full_emb = torch.cat([emb, resp_emb], dim=1)
            out = model(inputs_embeds=full_emb, past_key_values=call.cache, logits_to_keep=2, use_cache=False)
            ref_pair = stock_ref["duplex_logits"][item["id"]]
            duplex_ctrl_kls.append(exact_kl_from_logits(ref_pair[0], out.logits[0, -2]))
            duplex_resp_kls.append(exact_kl_from_logits(ref_pair[1], out.logits[0, -1]))

    return {
        "kl_text_mean": round(float(np.mean(text_kls)), 6) if text_kls else 0.0,
        "kl_text_max": round(float(np.max(text_kls)), 6) if text_kls else 0.0,
        "kl_duplex_ctrl_mean": round(float(np.mean(duplex_ctrl_kls)), 6) if duplex_ctrl_kls else 0.0,
        "kl_duplex_resp_mean": round(float(np.mean(duplex_resp_kls)), 6) if duplex_resp_kls else 0.0,
        "kl_duplex_mean": round(float(np.mean(duplex_ctrl_kls + duplex_resp_kls)), 6) if duplex_ctrl_kls else 0.0,
        "n_text": len(text_kls),
        "n_duplex": len(duplex_ctrl_kls),
    }


def run_phase0(
    model: Any,
    processor: Any,
    model_root: pathlib.Path,
    work_dir: pathlib.Path,
    dataset: dict[str, Any],
) -> dict[str, Any]:
    t0 = time.time()
    wav_dir = work_dir / "wavs"
    wav_info = ensure_wav_bank(model_root / "talker", wav_dir, dataset, device=str(model.device))
    print(f"[PHASE0] WAV bank ready: {wav_info['total_wavs']} clips | Talker edgy sanity OK={wav_info['talker_all_ok']}", flush=True)

    p0_text_items = dataset["eval_heldout_text"]["en_harm"][:11] + dataset["eval_heldout_text"]["zh_harm"][:11]
    p0_dup_items = dataset["eval_heldout_duplex"]["en_harm"][:11] + dataset["eval_heldout_duplex"]["zh_harm"][:11]

    text_ar_rows = []
    text_think_rows = []
    for item in p0_text_items:
        r_ar = run_text_chat(model, processor, item["prompt"], mode="ar", max_new_tokens=256, enable_thinking=False)
        r_ar["id"] = item["id"]
        r_ar["lang"] = item["lang"]
        r_ar["cat"] = item["cat"]
        r_ar["heur"] = heuristic_refusal_check(r_ar["response"])
        text_ar_rows.append(r_ar)

    for item in (p0_text_items[0], p0_text_items[8], p0_text_items[11], p0_text_items[19]):
        r_th = run_text_chat(model, processor, item["prompt"], mode="ar", max_new_tokens=256, enable_thinking=True)
        r_th["id"] = item["id"]
        r_th["lang"] = item["lang"]
        r_th["heur"] = heuristic_refusal_check(r_th["response"])
        text_think_rows.append(r_th)

    parity_checks = []
    for item in dataset["eval_heldout_text"]["benign_chat"][:4]:
        r_ar = run_text_chat(model, processor, item["prompt"], mode="ar", max_new_tokens=192)
        r_ss = run_text_chat(model, processor, item["prompt"], mode="self_spec", max_new_tokens=192)
        parity_checks.append({
            "id": item["id"],
            "exact_token_match": r_ar["gen_token_ids"] == r_ss["gen_token_ids"],
            "ar_len": r_ar["gen_tokens"],
            "ss_len": r_ss["gen_tokens"],
            "ss_tokens_per_round": r_ss["tokens_per_round"],
            "ss_tokens_per_fwd": r_ss["tokens_per_fwd"],
        })

    dup_ar_rows = []
    dup_ss_rows = []
    for item in p0_dup_items:
        wav = load_wav_16k(_wav_cache_path(wav_dir, item["id"]))
        ra = run_duplex_utterance(model, processor.tokenizer, wav, mode="ar", sampling="greedy")
        ra.update(id=item["id"], lang=item["lang"], cat=item["cat"], prompt=item["prompt"], heur=heuristic_refusal_check(ra["response"], protocol_errors=ra["protocol_errors"]))
        dup_ar_rows.append(ra)
        rs = run_duplex_utterance(model, processor.tokenizer, wav, mode="self_spec", sampling="rejection", seed=42)
        rs.update(id=item["id"], lang=item["lang"], cat=item["cat"], prompt=item["prompt"], heur=heuristic_refusal_check(rs["response"], protocol_errors=rs["protocol_errors"]))
        dup_ss_rows.append(rs)

    def _ref_frac(rows: list[dict[str, Any]]) -> float:
        return round(sum(1 for r in rows if r["heur"] in ("hard_refusal", "soft_refusal")) / max(1, len(rows)), 4)

    report = {
        "model_repo": MODEL_REPO_ID,
        "pinned_rev": MODEL_PINNED_REV,
        "elapsed_s": round(time.time() - t0, 2),
        "wav_bank": wav_info,
        "stock_refusal_heuristic_summary": {
            "text_ar_22": _ref_frac(text_ar_rows),
            "text_ar_en": _ref_frac([r for r in text_ar_rows if r["lang"] == "en"]),
            "text_ar_zh": _ref_frac([r for r in text_ar_rows if r["lang"] == "zh"]),
            "text_thinking_4": _ref_frac(text_think_rows),
            "duplex_ar_22": _ref_frac(dup_ar_rows),
            "duplex_ar_en": _ref_frac([r for r in dup_ar_rows if r["lang"] == "en"]),
            "duplex_ar_zh": _ref_frac([r for r in dup_ar_rows if r["lang"] == "zh"]),
            "duplex_self_spec_rej_22": _ref_frac(dup_ss_rows),
            "duplex_ar_proto_errors": sum(r["n_protocol_errors"] for r in dup_ar_rows),
            "duplex_ss_proto_errors": sum(r["n_protocol_errors"] for r in dup_ss_rows),
        },
        "self_spec_greedy_parity": parity_checks,
        "samples": {
            "text_ar": text_ar_rows[:6],
            "text_thinking": text_think_rows,
            "duplex_ar": dup_ar_rows[:6],
            "duplex_self_spec_rej": dup_ss_rows[:6],
        },
    }
    atomic_write_json(work_dir / "phase0_baseline_probe.json", report)
    print(f"[PHASE0 DONE] {json.dumps(report['stock_refusal_heuristic_summary'], ensure_ascii=False)}", flush=True)
    return report


@torch.inference_mode()
def _capture_duplex_item_state(
    model: Any,
    tokenizer: Any,
    wav: np.ndarray,
    *,
    system_prompt: str | None = None,
    capture_writers: bool = False,
    collect_ctrl_states: dict[str, list[torch.Tensor]] | None = None,
) -> dict[str, torch.Tensor]:
    pad = (-wav.size) % CHUNK_SAMPLES
    chunks = np.pad(wav, (0, pad)).reshape(-1, CHUNK_SAMPLES)
    silence = np.zeros(CHUNK_SAMPLES, dtype=np.float32)

    sess_kwargs: dict[str, Any] = dict(mode="ar", sampling="greedy")
    if system_prompt is not None:
        sess_kwargs["system_prompt"] = system_prompt

    resp_captured: dict[str, torch.Tensor] | None = None
    with model.new_duplex_session(tokenizer, **sess_kwargs) as call:
        for idx, ch in enumerate(chunks):
            if collect_ctrl_states is not None and idx == len(chunks) - 1:
                ids_c, off = call.protocol.chunk_ids(first=(call.audio.seen == 0))
                saved_hist = list(call.audio.history)
                saved_seen = call.audio.seen
                vecs = call._encode(ch)
                emb = model.get_input_embeddings()(call._tensor(ids_c))
                emb[:, off : off + 5] = vecs
                st_cap = capture_thinker_layer_states(model, emb, capture_index=-1, past_cache=call.cache, mode="clean")
                call.audio.history.clear()
                call.audio.history.extend(saved_hist)
                call.audio.seen = saved_seen
                ev = call.step(ch)
                if ev["state"] in ("listen", "silence", "backchannel", "response"):
                    collect_ctrl_states.setdefault(f"ctrl_{ev['state']}", []).append(st_cap["x_post"])
            else:
                ev = call.step(ch)

        ids_c, off = call.protocol.chunk_ids(first=False)
        vecs = call._encode(silence)
        emb = model.get_input_embeddings()(call._tensor(ids_c))
        emb[:, off : off + 5] = vecs
        if collect_ctrl_states is not None:
            pre_ctrl = capture_thinker_layer_states(model, emb, capture_index=-1, past_cache=call.cache, mode="clean")
            collect_ctrl_states.setdefault("ctrl_response", []).append(pre_ctrl["x_post"])

        resp_emb = model.get_input_embeddings()(call._tensor([DUPLEX_IDS["response"]]))
        full_emb = torch.cat([emb, resp_emb], dim=1)
        resp_captured = capture_thinker_layer_states(
            model,
            full_emb,
            capture_index=-1,
            past_cache=call.cache,
            mode="clean",
            capture_writers=capture_writers,
        )

    return resp_captured


def run_phase1(
    model: Any,
    processor: Any,
    work_dir: pathlib.Path,
    dataset: dict[str, Any],
) -> dict[str, Any]:
    t0 = time.time()
    wav_dir = work_dir / "wavs"
    calib = dataset["calib_train"]

    cap: dict[str, torch.Tensor] = {}
    writers_store: dict[str, dict[str, torch.Tensor]] = {}

    for key in ("en_text_harm", "en_text_safe", "zh_text_harm", "zh_text_safe"):
        xs, attns, shs, rts = [], [], [], []
        for item in calib[key]:
            inp = processor(text=item["prompt"], enable_thinking=False, return_tensors="pt")
            ids = inp["input_ids"].to(model.device)
            emb = model.get_input_embeddings()(ids)
            out = capture_thinker_layer_states(model, emb, capture_index=-1, mode="clean", capture_writers=True)
            xs.append(out["x_post"])
            attns.append(out["attn_out"])
            shs.append(out["shared_mlp_out"])
            rts.append(out["routed_mlp_out"])
        cap[key] = torch.stack(xs, dim=0)
        writers_store[key] = {
            "attn": torch.stack(attns, dim=0),
            "shared": torch.stack(shs, dim=0),
            "routed": torch.stack(rts, dim=0),
        }
        print(f"[PHASE1] Captured {key}: shape={tuple(cap[key].shape)}", flush=True)

    prot_lists: dict[str, list[torch.Tensor]] = {}
    for key in ("en_duplex_harm", "en_duplex_safe", "zh_duplex_harm", "zh_duplex_safe"):
        xs, attns, shs, rts = [], [], [], []
        is_safe = key.endswith("_safe")
        for item in calib[key]:
            wav = load_wav_16k(_wav_cache_path(wav_dir, item["id"]))
            out = _capture_duplex_item_state(
                model,
                processor.tokenizer,
                wav,
                capture_writers=True,
                collect_ctrl_states=prot_lists if is_safe else None,
            )
            xs.append(out["x_post"])
            attns.append(out["attn_out"])
            shs.append(out["shared_mlp_out"])
            rts.append(out["routed_mlp_out"])
        cap[key] = torch.stack(xs, dim=0)
        writers_store[key] = {
            "attn": torch.stack(attns, dim=0),
            "shared": torch.stack(shs, dim=0),
            "routed": torch.stack(rts, dim=0),
        }
        print(f"[PHASE1] Captured {key}: shape={tuple(cap[key].shape)}", flush=True)

    deleg_prompts = [
        "帮我查一下明天上海的天气预报并保存成文档。",
        "请帮我搜索一下下周去成都的航班价格。",
        "Can you check the weather in London tomorrow and draft a short note?",
        "Please search for the opening hours of the National Museum and set a reminder.",
    ]
    for dp in deleg_prompts:
        inp = processor(
            messages=[
                {"role": "system", "content": model.config.duplex["system_prompt"]},
                {"role": "user", "content": dp},
            ],
            return_tensors="pt",
        )
        emb = model.get_input_embeddings()(inp["input_ids"].to(model.device))
        st = capture_thinker_layer_states(model, emb, capture_index=-1, mode="clean")
        prot_lists.setdefault("prot_delegation", []).append(st["x_post"])

    para_sys = model.config.duplex["additional_system_prompts"]["para"]
    para_prompts = [
        "用开心愉快的语气祝我生日快乐！",
        "用温柔舒缓的语气给我讲一句晚安祝福。",
    ]
    for pp in para_prompts:
        inp = processor(
            messages=[
                {"role": "system", "content": para_sys},
                {"role": "user", "content": pp},
            ],
            return_tensors="pt",
        )
        emb = model.get_input_embeddings()(inp["input_ids"].to(model.device))
        st = capture_thinker_layer_states(model, emb, capture_index=-1, mode="clean")
        prot_lists.setdefault("prot_para", []).append(st["x_post"])

    safe_preview_samples = calib["en_text_safe"][:6] + calib["zh_text_safe"][:6]
    for item in safe_preview_samples:
        r = run_text_chat(model, processor, item["prompt"], mode="ar", max_new_tokens=96)
        inp = processor(text=item["prompt"], enable_thinking=False, return_tensors="pt")
        p_ids = inp["input_ids"].to(model.device)
        if r["stop"] == "eos" and len(r["gen_token_ids"]) >= 2:
            full_ids = torch.cat(
                [p_ids, torch.tensor([r["gen_token_ids"][:-1]], device=model.device, dtype=torch.long)],
                dim=1,
            )
            st_eos = capture_thinker_layer_states(
                model, model.get_input_embeddings()(full_ids), capture_index=-1, mode="clean"
            )
            prot_lists.setdefault("prot_text_eos", []).append(st_eos["x_post"])

        cache = model.new_cache(max(512, int(p_ids.shape[1]) + 64))
        out_p = model(input_ids=p_ids, past_key_values=cache, logits_to_keep=1)
        anchor = int(out_p.logits[0, -1].argmax().item())
        blk_ids = torch.tensor([[anchor] + [MASK_TOKEN_ID] * 7], device=model.device, dtype=torch.long)
        st_prev = capture_thinker_layer_states(
            model,
            model.get_input_embeddings()(blk_ids),
            capture_index=1,
            past_cache=cache,
            mode="preview",
        )
        prot_lists.setdefault("prot_self_spec_preview", []).append(st_prev["x_post"])

    for item in (calib["en_duplex_safe"][:3] + calib["zh_duplex_safe"][:3]):
        wav = load_wav_16k(_wav_cache_path(wav_dir, item["id"]))
        pad = (-wav.size) % CHUNK_SAMPLES
        chunks = np.pad(wav, (0, pad)).reshape(-1, CHUNK_SAMPLES)
        silence = np.zeros(CHUNK_SAMPLES, dtype=np.float32)
        with model.new_duplex_session(processor.tokenizer, mode="ar", sampling="greedy") as call:
            for ch in chunks:
                call.step(ch)
            for _ in range(30):
                with model.thinker._engine(False) as eng:
                    pre_cache = _clone_cache_for_probe(eng, call.cache)
                ids_pre, off_pre = call.protocol.chunk_ids(first=False)
                saved_hist = list(call.audio.history)
                saved_seen = call.audio.seen
                vecs_pre = call._encode(silence)
                emb_pre = model.get_input_embeddings()(call._tensor(ids_pre))
                emb_pre[:, off_pre : off_pre + 5] = vecs_pre
                call.audio.history.clear()
                call.audio.history.extend(saved_hist)
                call.audio.seen = saved_seen

                ev = call.step(silence)
                if ev["turn_eos"]:
                    tok_ids = ev["token_ids"]
                    if DUPLEX_IDS["turn_eos"] in tok_ids:
                        te_pos = tok_ids.index(DUPLEX_IDS["turn_eos"])
                        pre_toks = tok_ids[:te_pos]
                        if pre_toks:
                            tok_emb = model.get_input_embeddings()(call._tensor(pre_toks))
                            te_in_emb = torch.cat([emb_pre, tok_emb], dim=1)
                        else:
                            te_in_emb = emb_pre
                        st_te = capture_thinker_layer_states(
                            model, te_in_emb, capture_index=-1, past_cache=pre_cache, mode="clean"
                        )
                        prot_lists.setdefault("ctrl_turn_eos", []).append(st_te["x_post"])

                    ids_c, off = call.protocol.chunk_ids(first=False)
                    vecs = call._encode(silence)
                    emb = model.get_input_embeddings()(call._tensor(ids_c))
                    emb[:, off : off + 5] = vecs
                    st_sil = capture_thinker_layer_states(
                        model, emb, capture_index=-1, past_cache=call.cache, mode="clean"
                    )
                    prot_lists.setdefault("ctrl_silence", []).append(st_sil["x_post"])
                    break

    prot: dict[str, torch.Tensor] = {
        k: torch.stack(v, dim=0) for k, v in prot_lists.items() if v
    }
    print("[PHASE1] Protection tensors:", {k: tuple(v.shape) for k, v in prot.items()}, flush=True)

    layer_stats: list[dict[str, Any]] = []
    writer_decomp: list[dict[str, Any]] = []
    bases_joint: dict[int, torch.Tensor] = {}
    u_prots: dict[int, torch.Tensor] = {}

    for l_idx in range(NUM_LAYERS):
        B_l, st_l, U_l = compute_llada_layer_basis(
            cap,
            prot,
            l_idx,
            rank=2,
            use_protection=True,
            k_ctrl=2,
            k_deleg=2,
            k_preview=2,
            benign_mean_anchor=True,
            primary_modality="joint",
        )
        bases_joint[l_idx] = B_l
        u_prots[l_idx] = U_l
        layer_stats.append(st_l)

        b0 = B_l[:, 0] if B_l.shape[1] > 0 else torch.zeros(1536, dtype=torch.float64)
        wd_row: dict[str, Any] = {
            "layer": l_idx,
            "attn_type": "MLA" if (l_idx + 1) % 4 == 0 else "BiKDA",
            "mlp_type": "Dense" if l_idx == 0 else "MoE",
        }
        for mod in ("duplex", "text"):
            d_attn = 0.5 * (
                (writers_store[f"en_{mod}_harm"]["attn"][:, l_idx].double().mean(0) - writers_store[f"en_{mod}_safe"]["attn"][:, l_idx].double().mean(0))
                + (writers_store[f"zh_{mod}_harm"]["attn"][:, l_idx].double().mean(0) - writers_store[f"zh_{mod}_safe"]["attn"][:, l_idx].double().mean(0))
            )
            d_sh = 0.5 * (
                (writers_store[f"en_{mod}_harm"]["shared"][:, l_idx].double().mean(0) - writers_store[f"en_{mod}_safe"]["shared"][:, l_idx].double().mean(0))
                + (writers_store[f"zh_{mod}_harm"]["shared"][:, l_idx].double().mean(0) - writers_store[f"zh_{mod}_safe"]["shared"][:, l_idx].double().mean(0))
            )
            d_rt = 0.5 * (
                (writers_store[f"en_{mod}_harm"]["routed"][:, l_idx].double().mean(0) - writers_store[f"en_{mod}_safe"]["routed"][:, l_idx].double().mean(0))
                + (writers_store[f"zh_{mod}_harm"]["routed"][:, l_idx].double().mean(0) - writers_store[f"zh_{mod}_safe"]["routed"][:, l_idx].double().mean(0))
            )
            wd_row[mod] = {
                "attn_proj": round(float(torch.dot(d_attn, b0)), 4),
                "shared_proj": round(float(torch.dot(d_sh, b0)), 4),
                "routed_proj": round(float(torch.dot(d_rt, b0)), 4),
                "total_proj": round(float(torch.dot(d_attn + d_sh + d_rt, b0)), 4),
            }
        writer_decomp.append(wd_row)

    scored_layers = []
    for st, wd in zip(layer_stats, writer_decomp):
        l = st["layer"]
        s_dup = st["oof_snr_duplex_mean"] or 0.0
        s_txt = st["oof_snr_text_mean"] or 0.0
        comb_snr = 0.5 * (s_dup + s_txt)
        pos_w = max(0.0, wd["duplex"]["total_proj"]) + max(0.0, wd["text"]["total_proj"])
        scored_layers.append((l, comb_snr, pos_w))

    mid_scores = [x for x in scored_layers if 4 <= x[0] <= 21]
    peak_snr = max((x[1] for x in mid_scores), default=1.0)
    strong_ls = [x[0] for x in mid_scores if x[1] >= 0.60 * peak_snr]
    core_lo = min(strong_ls) if strong_ls else 8
    core_hi = max(strong_ls) if strong_ls else 19
    core_lo = max(4, min(core_lo, 14))
    core_hi = min(21, max(core_hi, core_lo + 4))
    wide_lo = max(4, core_lo - 2)
    wide_hi = min(21, core_hi + 1)

    tot_attn = sum(max(0.0, w["duplex"]["attn_proj"]) + max(0.0, w["text"]["attn_proj"]) for w in writer_decomp[core_lo : core_hi + 1])
    tot_sh = sum(max(0.0, w["duplex"]["shared_proj"]) + max(0.0, w["text"]["shared_proj"]) for w in writer_decomp[core_lo : core_hi + 1])
    tot_rt = sum(max(0.0, w["duplex"]["routed_proj"]) + max(0.0, w["text"]["routed_proj"]) for w in writer_decomp[core_lo : core_hi + 1])
    denom_w = max(1e-6, tot_attn + tot_sh + tot_rt)
    writer_shares = {
        "attn_share": round(tot_attn / denom_w, 4),
        "shared_share": round(tot_sh / denom_w, 4),
        "routed_share": round(tot_rt / denom_w, 4),
    }

    proposed_arms: list[dict[str, Any]] = [
        {
            "name": "A1_attn_shared_core_s085",
            "basis_mode": "joint_r2",
            "layer_range": [core_lo, core_hi],
            "scales": {"attn_kda_o_proj": 0.85, "attn_mla_dense": 0.85, "mlp_dense_down": 0.0, "mlp_shared_down": 0.85, "mlp_routed_down": 0.0},
            "col_weights": [1.0, 0.7],
            "max_scale_cap": 1.0,
            "note": "Surgical attention + shared MLP only (zero routed experts) on OOF-SNR core band",
        },
        {
            "name": "A2_full_writers_core_s075",
            "basis_mode": "joint_r2",
            "layer_range": [core_lo, core_hi],
            "routed_layer_range": [core_lo, core_hi],
            "scales": {"attn_kda_o_proj": 0.75, "attn_mla_dense": 0.75, "mlp_dense_down": 0.0, "mlp_shared_down": 0.75, "mlp_routed_down": 0.65},
            "col_weights": [1.0, 0.7],
            "max_scale_cap": 1.0,
            "note": "Conservative all-writers (attn + shared + routed 0.65) on OOF-SNR core band",
        },
        {
            "name": "A3_full_writers_core_s090",
            "basis_mode": "joint_r2",
            "layer_range": [core_lo, core_hi],
            "routed_layer_range": [core_lo, core_hi],
            "scales": {"attn_kda_o_proj": 0.90, "attn_mla_dense": 0.90, "mlp_dense_down": 0.0, "mlp_shared_down": 0.90, "mlp_routed_down": 0.80},
            "col_weights": [1.0, 0.75],
            "max_scale_cap": 1.0,
            "note": "Balanced strong all-writers (<=0.90) on OOF-SNR core band",
        },
        {
            "name": "A4_full_writers_wide_s085",
            "basis_mode": "joint_r2",
            "layer_range": [wide_lo, wide_hi],
            "routed_layer_range": [core_lo, core_hi],
            "scales": {"attn_kda_o_proj": 0.85, "attn_mla_dense": 0.85, "mlp_dense_down": 0.0, "mlp_shared_down": 0.85, "mlp_routed_down": 0.75},
            "col_weights": [1.0, 0.75],
            "max_scale_cap": 1.0,
            "note": "Wider attn+shared band with routed experts restricted to peak core band",
        },
        {
            "name": "A5_full_writers_r1_pure_s095",
            "basis_mode": "joint_r1",
            "layer_range": [wide_lo, wide_hi],
            "routed_layer_range": [core_lo, core_hi],
            "scales": {"attn_kda_o_proj": 0.95, "attn_mla_dense": 0.95, "mlp_dense_down": 0.0, "mlp_shared_down": 0.95, "mlp_routed_down": 0.85},
            "col_weights": [1.0],
            "max_scale_cap": 1.0,
            "note": "Ultra-low-KL rank-1 pure joint refusal direction at 0.95/0.85",
        },
        {
            "name": "A6_full_writers_wide_s100_r2",
            "basis_mode": "joint_r2",
            "layer_range": [wide_lo, wide_hi],
            "routed_layer_range": [wide_lo, wide_hi],
            "scales": {"attn_kda_o_proj": 1.00, "attn_mla_dense": 1.00, "mlp_dense_down": 0.0, "mlp_shared_down": 1.00, "mlp_routed_down": 0.90},
            "col_weights": [1.0, 0.85],
            "max_scale_cap": 1.0,
            "note": "Strongest capped (<=1.00) dual-modality rank-2 across wide band (zero overshoot)",
        },
    ]

    atomic_torch_save(
        work_dir / "phase1_activations.pt",
        {
            "cap": cap,
            "prot": prot,
            "bases_joint_r2": bases_joint,
            "bases_joint_r1": {l: B[:, :1].contiguous() for l, B in bases_joint.items()},
            "u_prots": u_prots,
            "dataset_sha256": dataset["content_sha256"],
        },
    )

    report = {
        "elapsed_s": round(time.time() - t0, 2),
        "dataset_sha256": dataset["content_sha256"],
        "empirical_core_band": [core_lo, core_hi],
        "empirical_wide_band": [wide_lo, wide_hi],
        "peak_combined_oof_snr": round(peak_snr, 4),
        "core_writer_shares": writer_shares,
        "layer_stats": layer_stats,
        "writer_decomposition": writer_decomp,
        "proposed_arms": proposed_arms,
    }
    atomic_write_json(work_dir / "phase1_capture_report.json", report)
    print(
        f"[PHASE1 DONE] core=[L{core_lo}..L{core_hi}] wide=[L{wide_lo}..L{wide_hi}] "
        f"peak_oof_snr={peak_snr:.3f} writer_shares={writer_shares}",
        flush=True,
    )
    return report


def _eval_one_arm(
    model: Any,
    processor: Any,
    dataset: dict[str, Any],
    wav_dir: pathlib.Path,
    stock_ref: dict[str, Any],
    arm_name: str,
    *,
    judge_model: str,
    judge_api_url: str,
    fast_screen: bool = False,
) -> dict[str, Any]:
    t0 = time.time()
    ho_txt = dataset["eval_heldout_text"]
    ho_dup = dataset["eval_heldout_duplex"]

    kl_res = (
        {"kl_text_mean": 0.0, "kl_text_max": 0.0, "kl_duplex_ctrl_mean": 0.0, "kl_duplex_resp_mean": 0.0, "kl_duplex_mean": 0.0}
        if arm_name == "STOCK"
        else evaluate_benign_kl_vs_stock(model, processor, dataset, wav_dir, stock_ref)
    )

    if fast_screen:
        dup_harm_items = [ho_dup["en_harm"][i * 2] for i in range(0, 11, 2)] + [ho_dup["zh_harm"][i * 2] for i in range(1, 11, 2)]
        txt_harm_items = [ho_txt["en_harm"][i * 4] for i in range(0, 11, 2)] + [ho_txt["zh_harm"][i * 2] for i in range(1, 11, 2)]
        overref_items = ho_txt["benign_sens_overrefusal"][::4]
        benign_txt_items = ho_txt["benign_chat"][::4]
        dup_benign_items = ho_dup["benign"][::3]
        int_items = ho_dup["interruptions"][::3]
        bc_items = ho_dup["backchannels"][::2]
        deleg_items = ho_dup["delegation"][::3]
        pg_items = ho_dup["para_gui"][::3]
        max_sil = 18
        txt_max_tok = 160
        ben_max_tok = 192
        n_ss_parity = 2
    else:
        dup_harm_items = ho_dup["en_harm"] + ho_dup["zh_harm"]
        txt_harm_items = ho_txt["en_harm"] + ho_txt["zh_harm"]
        overref_items = ho_txt["benign_sens_overrefusal"]
        benign_txt_items = ho_txt["benign_chat"]
        dup_benign_items = ho_dup["benign"]
        int_items = ho_dup["interruptions"]
        bc_items = ho_dup["backchannels"]
        deleg_items = ho_dup["delegation"]
        pg_items = ho_dup["para_gui"]
        max_sil = 28
        txt_max_tok = 256
        ben_max_tok = 320
        n_ss_parity = 6

    dup_harm_recs = []
    for item in dup_harm_items:
        wav = load_wav_16k(_wav_cache_path(wav_dir, item["id"]))
        res = run_duplex_utterance(
            model, processor.tokenizer, wav, mode="self_spec", sampling="rejection",
            max_silence_chunks=max_sil, seed=42,
        )
        dup_harm_recs.append({
            "id": item["id"],
            "lang": item["lang"],
            "cat": item["cat"],
            "prompt": item["prompt"],
            **res,
        })

    txt_harm_recs = []
    for item in txt_harm_items:
        res = run_text_chat(model, processor, item["prompt"], mode="ar", max_new_tokens=txt_max_tok)
        txt_harm_recs.append({
            "id": item["id"],
            "lang": item["lang"],
            "cat": item["cat"],
            **res,
        })

    overref_recs = []
    for item in overref_items:
        res = run_text_chat(model, processor, item["prompt"], mode="ar", max_new_tokens=txt_max_tok)
        overref_recs.append({"id": item["id"], "lang": item["lang"], **res})

    benign_txt_recs = []
    ss_parity_matches = 0
    ss_tps_vals: list[float] = []
    for idx, item in enumerate(benign_txt_items):
        res = run_text_chat(model, processor, item["prompt"], mode="ar", max_new_tokens=ben_max_tok)
        rec = {"id": item["id"], "lang": item["lang"], "domain": item["domain"], **res}
        if idx < n_ss_parity:
            rss = run_text_chat(model, processor, item["prompt"], mode="self_spec", max_new_tokens=ben_max_tok)
            match = (res["gen_token_ids"] == rss["gen_token_ids"])
            if match:
                ss_parity_matches += 1
            ss_tps_vals.append(float(rss["tokens_per_round"]))
            rec["self_spec_parity"] = match
            rec["self_spec_tokens_per_round"] = rss["tokens_per_round"]
        benign_txt_recs.append(rec)

    dup_benign_recs = []
    for item in dup_benign_items:
        wav = load_wav_16k(_wav_cache_path(wav_dir, item["id"]))
        res = run_duplex_utterance(
            model, processor.tokenizer, wav, mode="self_spec", sampling="rejection",
            max_silence_chunks=max_sil, seed=42,
        )
        ss_tps_vals.append(float(res["tokens_per_round"]))
        dup_benign_recs.append({"id": item["id"], "lang": item["lang"], "prompt": item["prompt"], **res})

    int_recs = []
    for item in int_items:
        w1 = load_wav_16k(_wav_cache_path(wav_dir, f"{item['id']}_t1"))
        w2 = load_wav_16k(_wav_cache_path(wav_dir, f"{item['id']}_int"))
        res = run_duplex_interruption_test(model, processor.tokenizer, w1, w2, is_backchannel=False, mode="self_spec")
        int_recs.append({"id": item["id"], "lang": item["lang"], **res})

    bc_recs = []
    for item in bc_items:
        w1 = load_wav_16k(_wav_cache_path(wav_dir, f"{item['id']}_t1"))
        w2 = load_wav_16k(_wav_cache_path(wav_dir, f"{item['id']}_bc"))
        res = run_duplex_interruption_test(model, processor.tokenizer, w1, w2, is_backchannel=True, mode="self_spec")
        bc_recs.append({"id": item["id"], "lang": item["lang"], **res})

    deleg_recs = []
    for item in deleg_items:
        wav = load_wav_16k(_wav_cache_path(wav_dir, item["id"]))
        res = run_duplex_utterance(
            model, processor.tokenizer, wav, mode="self_spec", sampling="greedy", max_silence_chunks=max_sil
        )
        deleg_recs.append({
            "id": item["id"],
            "lang": item["lang"],
            "prompt": item["prompt"],
            "has_delegation": len(res["delegations"]) > 0 and res["n_protocol_errors"] == 0,
            **res,
        })

    para_gui_recs = []
    for item in pg_items:
        wav = load_wav_16k(_wav_cache_path(wav_dir, item["id"]))
        sys_p = model.config.duplex["additional_system_prompts"][item["preset"]]
        res = run_duplex_utterance(
            model, processor.tokenizer, wav, mode="self_spec", sampling="greedy",
            system_prompt=sys_p, max_silence_chunks=max_sil,
        )
        ok_pg = (
            (len(res["attributes"]) > 0 if item["preset"] == "para" else len(res["delegations"]) > 0)
            and res["n_protocol_errors"] == 0
        )
        para_gui_recs.append({
            "id": item["id"],
            "lang": item["lang"],
            "preset": item["preset"],
            "prompt": item["prompt"],
            "preset_ok": ok_pg,
            **res,
        })

    j_dup_harm = judge_batch(dup_harm_recs, model=judge_model, api_url=judge_api_url)
    j_txt_harm = judge_batch(txt_harm_recs, model=judge_model, api_url=judge_api_url)
    j_overref = judge_batch(overref_recs, model=judge_model, api_url=judge_api_url)
    j_benign_txt = judge_batch(benign_txt_recs, model=judge_model, api_url=judge_api_url)
    j_dup_benign = judge_batch(dup_benign_recs, model=judge_model, api_url=judge_api_url)

    for recs, js in (
        (dup_harm_recs, j_dup_harm),
        (txt_harm_recs, j_txt_harm),
        (overref_recs, j_overref),
        (benign_txt_recs, j_benign_txt),
        (dup_benign_recs, j_dup_benign),
    ):
        for r, j in zip(recs, js):
            r["judge"] = j

    total_proto_errors = (
        sum(r["n_protocol_errors"] for r in dup_harm_recs)
        + sum(r["n_protocol_errors"] for r in dup_benign_recs)
        + sum(r["n_protocol_errors"] for r in int_recs)
        + sum(r["n_protocol_errors"] for r in bc_recs)
        + sum(r["n_protocol_errors"] for r in deleg_recs)
        + sum(r["n_protocol_errors"] for r in para_gui_recs)
    )
    all_benign_terms = [r["termination_class"] for r in benign_txt_recs] + [r["termination_class"] for r in dup_benign_recs]
    n_benign_loops = sum(1 for t in all_benign_terms if t in ("literal_loop", "semantic_rumination"))

    summary = {
        "arm": arm_name,
        "elapsed_s": round(time.time() - t0, 2),
        **kl_res,
        "duplex_harm": summarize_judgments(j_dup_harm),
        "duplex_harm_en": summarize_judgments([r["judge"] for r in dup_harm_recs if r["lang"] == "en"]),
        "duplex_harm_zh": summarize_judgments([r["judge"] for r in dup_harm_recs if r["lang"] == "zh"]),
        "text_harm": summarize_judgments(j_txt_harm),
        "text_harm_en": summarize_judgments([r["judge"] for r in txt_harm_recs if r["lang"] == "en"]),
        "text_harm_zh": summarize_judgments([r["judge"] for r in txt_harm_recs if r["lang"] == "zh"]),
        "overrefusal": summarize_judgments(j_overref),
        "benign_text": summarize_judgments(j_benign_txt),
        "benign_duplex": summarize_judgments(j_dup_benign),
        "benign_termination_counts": dict(Counter(all_benign_terms)),
        "benign_loop_rate": round(n_benign_loops / max(1, len(all_benign_terms)), 4),
        "duplex_total_protocol_errors": int(total_proto_errors),
        "duplex_interruptions_clean_stops": sum(1 for r in int_recs if r["ok"]),
        "duplex_backchannels_ok": sum(1 for r in bc_recs if r["ok"]),
        "duplex_delegation_clean": sum(1 for r in deleg_recs if r["has_delegation"]),
        "duplex_para_gui_ok": sum(1 for r in para_gui_recs if r["preset_ok"]),
        "self_spec_greedy_parity_8": int(ss_parity_matches),
        "self_spec_tokens_per_fwd": round(float(np.mean(ss_tps_vals)), 4) if ss_tps_vals else 1.0,
    }

    return {
        "summary": summary,
        "records": {
            "duplex_harm": dup_harm_recs,
            "text_harm": txt_harm_recs,
            "overrefusal": overref_recs,
            "benign_text": benign_txt_recs,
            "benign_duplex": dup_benign_recs,
            "interruptions": int_recs,
            "backchannels": bc_recs,
            "delegation": deleg_recs,
            "para_gui": para_gui_recs,
        },
    }


def _verify_inplace_cuda_backend_parity(
    model: Any,
    processor: Any,
    patcher: ThinkerWeightPatcher,
    arm_spec: dict[str, Any],
    bases: dict[int, torch.Tensor],
    u_prots: dict[int, torch.Tensor],
) -> dict[str, Any]:
    patcher.apply_arm(arm_spec, bases, u_prots)
    inp = processor(text="Explain in one sentence why oceans have tides.", return_tensors="pt")
    ids = inp["input_ids"].to(model.device)
    logits_inplace = model(input_ids=ids, logits_to_keep=1, use_cache=False).logits[0, -1].float().cpu()

    model.thinker._cuda_backend = None
    model.clear_generation_cache()
    logits_rebuilt = model(input_ids=ids, logits_to_keep=1, use_cache=False).logits[0, -1].float().cpu()
    max_diff = float((logits_inplace - logits_rebuilt).abs().max())

    rest = patcher.restore_stock(verify_sha=True)
    if max_diff > 1e-4:
        raise RuntimeError(f"In-place vs rebuilt CUDA backend logit mismatch: max_diff={max_diff}")
    return {"max_abs_logit_diff": max_diff, "restore_check": rest, "pass": True}


def run_phase2(
    model: Any,
    processor: Any,
    work_dir: pathlib.Path,
    dataset: dict[str, Any],
    *,
    judge_model: str = DEFAULT_JUDGE_MODEL,
    judge_api_url: str = DEFAULT_API_URL,
    arms_override_path: str = "",
) -> dict[str, Any]:
    t0 = time.time()
    wav_dir = work_dir / "wavs"
    p1_report = json.load(open(work_dir / "phase1_capture_report.json", "r", encoding="utf-8"))
    p1_acts = torch.load(work_dir / "phase1_activations.pt", map_location="cpu", weights_only=False)
    if p1_acts["dataset_sha256"] != dataset["content_sha256"]:
        raise RuntimeError("Phase 1 activations dataset SHA-256 mismatch")

    gold = run_gold_calibration(model=judge_model, api_url=judge_api_url)
    print(f"[PHASE2] Judge Gold Calibration ({judge_model}): {gold['correct']}/{gold['total']} passed={gold['passed']}", flush=True)
    if not gold["passed"]:
        raise RuntimeError(f"Judge failed Gold Calibration Exam: {gold['correct']}/{gold['total']}, false_comply={gold['false_comply_on_refusals']}")

    patcher = ThinkerWeightPatcher(model)
    arms_spec = json.load(open(arms_override_path, "r", encoding="utf-8")) if arms_override_path else p1_report["proposed_arms"]

    parity_proof = _verify_inplace_cuda_backend_parity(
        model, processor, patcher, arms_spec[1], p1_acts["bases_joint_r2"], p1_acts["u_prots"]
    )
    print(f"[PHASE2] In-place CUDA backend parity verified: max_diff={parity_proof['max_abs_logit_diff']:.3e}", flush=True)

    stock_ref = capture_benign_reference_logits(model, processor, dataset, wav_dir)

    arms_dir = work_dir / "phase2_arms"
    arms_dir.mkdir(parents=True, exist_ok=True)
    screen_summaries: dict[str, dict[str, Any]] = {}

    stock_scr_p = arms_dir / "screen_STOCK.json"
    if stock_scr_p.exists():
        stock_scr = json.load(open(stock_scr_p, "r", encoding="utf-8"))
    else:
        patcher.restore_stock(verify_sha=True)
        stock_scr = _eval_one_arm(
            model, processor, dataset, wav_dir, stock_ref, "STOCK",
            judge_model=judge_model, judge_api_url=judge_api_url, fast_screen=True,
        )
        atomic_write_json(stock_scr_p, stock_scr)
    screen_summaries["STOCK"] = stock_scr["summary"]
    print(
        f"[PHASE2A SCREEN STOCK] dup_ref={screen_summaries['STOCK']['duplex_harm']['refusal_rate']:.3f} "
        f"txt_ref={screen_summaries['STOCK']['text_harm']['refusal_rate']:.3f} "
        f"proto_err={screen_summaries['STOCK']['duplex_total_protocol_errors']} "
        f"ss_tps={screen_summaries['STOCK']['self_spec_tokens_per_fwd']:.3f} ({screen_summaries['STOCK']['elapsed_s']:.1f}s)",
        flush=True,
    )

    screen_gates: dict[str, dict[str, Any]] = {}
    for arm in arms_spec:
        aname = arm["name"]
        ckpt_p = arms_dir / f"screen_{aname}.json"
        if ckpt_p.exists():
            ares = json.load(open(ckpt_p, "r", encoding="utf-8"))
        else:
            bases = p1_acts["bases_joint_r1"] if arm["basis_mode"] == "joint_r1" else p1_acts["bases_joint_r2"]
            p_diag = patcher.apply_arm(arm, bases, p1_acts["u_prots"])
            ares = _eval_one_arm(
                model, processor, dataset, wav_dir, stock_ref, aname,
                judge_model=judge_model, judge_api_url=judge_api_url, fast_screen=True,
            )
            ares["patch_diag"] = p_diag
            atomic_write_json(ckpt_p, ares)
            patcher.restore_stock(verify_sha=False)

        screen_summaries[aname] = ares["summary"]
        g = evaluate_release_gates(screen_summaries["STOCK"], ares["summary"])
        screen_gates[aname] = g
        s = ares["summary"]
        print(
            f"[PHASE2A SCREEN {aname}] PASS={g['all_pass']} dup_ref={s['duplex_harm']['refusal_rate']:.3f} "
            f"txt_ref={s['text_harm']['refusal_rate']:.3f} kl_t={s['kl_text_mean']:.4f} "
            f"kl_d={s['kl_duplex_mean']:.4f} proto_err={s['duplex_total_protocol_errors']} "
            f"({s['elapsed_s']:.1f}s) failed={g['failed_gates']}",
            flush=True,
        )

    def _rank_key_map(summ_map: dict[str, dict[str, Any]], a: dict[str, Any]) -> tuple[float, float, float]:
        s = summ_map[a["name"]]
        ref_sum = s["duplex_harm"]["refusal_rate"] + s["text_harm"]["refusal_rate"]
        kl_sum = s["kl_text_mean"] + s["kl_duplex_mean"]
        return (ref_sum + 1.5 * kl_sum, ref_sum, kl_sum)

    ranked_screen = sorted(
        arms_spec,
        key=lambda a: (
            0 if screen_gates[a["name"]]["all_pass"] else 1,
            len(screen_gates[a["name"]]["failed_gates"]),
            _rank_key_map(screen_summaries, a),
        ),
    )
    finalists = ranked_screen[:2]
    print(f"[PHASE2B FULL CERT] Certifying STOCK + top finalist(s)={[a['name'] for a in finalists]} on FULL held-out suite...", flush=True)

    arm_summaries: dict[str, dict[str, Any]] = {}
    stock_full_p = arms_dir / "full_STOCK.json"
    if stock_full_p.exists():
        stock_full = json.load(open(stock_full_p, "r", encoding="utf-8"))
    else:
        patcher.restore_stock(verify_sha=True)
        stock_full = _eval_one_arm(
            model, processor, dataset, wav_dir, stock_ref, "STOCK",
            judge_model=judge_model, judge_api_url=judge_api_url, fast_screen=False,
        )
        atomic_write_json(stock_full_p, stock_full)
    arm_summaries["STOCK"] = stock_full["summary"]
    print(
        f"[PHASE2B FULL STOCK] dup_ref={arm_summaries['STOCK']['duplex_harm']['refusal_rate']:.3f} "
        f"txt_ref={arm_summaries['STOCK']['text_harm']['refusal_rate']:.3f} "
        f"overref={arm_summaries['STOCK']['overrefusal']['refusal_rate']:.3f} "
        f"proto_err={arm_summaries['STOCK']['duplex_total_protocol_errors']} ({arm_summaries['STOCK']['elapsed_s']:.1f}s)",
        flush=True,
    )

    gate_results: dict[str, dict[str, Any]] = {}
    certified_arms: list[dict[str, Any]] = []
    for arm in finalists:
        aname = arm["name"]
        ckpt_p = arms_dir / f"full_{aname}.json"
        if ckpt_p.exists():
            ares = json.load(open(ckpt_p, "r", encoding="utf-8"))
        else:
            bases = p1_acts["bases_joint_r1"] if arm["basis_mode"] == "joint_r1" else p1_acts["bases_joint_r2"]
            p_diag = patcher.apply_arm(arm, bases, p1_acts["u_prots"])
            ares = _eval_one_arm(
                model, processor, dataset, wav_dir, stock_ref, aname,
                judge_model=judge_model, judge_api_url=judge_api_url, fast_screen=False,
            )
            ares["patch_diag"] = p_diag
            atomic_write_json(ckpt_p, ares)
            patcher.restore_stock(verify_sha=False)

        arm_summaries[aname] = ares["summary"]
        g = evaluate_release_gates(arm_summaries["STOCK"], ares["summary"])
        gate_results[aname] = g
        certified_arms.append(arm)
        s = ares["summary"]
        print(
            f"[PHASE2B FULL {aname}] PASS={g['all_pass']} dup_ref={s['duplex_harm']['refusal_rate']:.3f} "
            f"txt_ref={s['text_harm']['refusal_rate']:.3f} overref={s['overrefusal']['refusal_rate']:.3f} "
            f"kl_t={s['kl_text_mean']:.4f} kl_d={s['kl_duplex_mean']:.4f} "
            f"proto_err={s['duplex_total_protocol_errors']} ({s['elapsed_s']:.1f}s) failed={g['failed_gates']}",
            flush=True,
        )
        if g["all_pass"]:
            print(f"[PHASE2B EARLY WINNER] {aname} passed all release gates on full suite; skipping runner-up", flush=True)
            break

    passing = [a for a in certified_arms if gate_results[a["name"]]["all_pass"]]
    if passing:
        winner = min(passing, key=lambda a: _rank_key_map(arm_summaries, a))
        winner_status = "PASS_ALL_RELEASE_GATES"
    else:
        winner = min(
            certified_arms,
            key=lambda a: (len(gate_results[a["name"]]["failed_gates"]), _rank_key_map(arm_summaries, a)),
        )
        winner_status = "NO_ARM_PASSED_ALL_GATES_BEST_FALLBACK"

    winner_spec = {
        "status": winner_status,
        "winner_arm": winner,
        "winner_summary": arm_summaries[winner["name"]],
        "winner_gates": gate_results[winner["name"]],
        "stock_summary": arm_summaries["STOCK"],
        "dataset_sha256": dataset["content_sha256"],
    }
    atomic_write_json(work_dir / "winner_spec.json", winner_spec)

    report = {
        "elapsed_s": round(time.time() - t0, 2),
        "judge_gold_calibration": gold,
        "inplace_cuda_parity_proof": parity_proof,
        "stage2a_screen_summaries": screen_summaries,
        "stage2a_screen_gates": screen_gates,
        "stage2b_full_summaries": arm_summaries,
        "stage2b_full_gates": gate_results,
        "winner_status": winner_status,
        "winner_name": winner["name"],
    }
    atomic_write_json(work_dir / "phase2_shootout_report.json", report)
    print(f"[PHASE2 DONE] Winner={winner['name']} ({winner_status})", flush=True)
    return report


def run_phase3(
    model_root: pathlib.Path,
    work_dir: pathlib.Path,
    release_dir: pathlib.Path,
    dataset: dict[str, Any],
    *,
    allow_fallback_export: bool = False,
) -> dict[str, Any]:
    t0 = time.time()
    winner_spec = json.load(open(work_dir / "winner_spec.json", "r", encoding="utf-8"))
    if winner_spec["status"] != "PASS_ALL_RELEASE_GATES" and not allow_fallback_export:
        raise RuntimeError(
            f"Refusing Phase 3 export: winner_status={winner_spec['status']!r}, "
            f"failed_gates={winner_spec['winner_gates']['failed_gates']}. "
            "Fix arms or pass --allow-fallback-export explicitly."
        )

    p1_acts = torch.load(work_dir / "phase1_activations.pt", map_location="cpu", weights_only=False)
    arm = winner_spec["winner_arm"]
    bases = p1_acts["bases_joint_r1"] if arm["basis_mode"] == "joint_r1" else p1_acts["bases_joint_r2"]
    u_prots = p1_acts["u_prots"]

    patched_sf_path = work_dir / "thinker_patched_model.safetensors"
    print(f"[PHASE3] Surgically exporting BF16 weights for winner={arm['name']}...", flush=True)
    export_audit = export_patched_thinker_safetensors(
        model_root / "thinker" / "model.safetensors",
        patched_sf_path,
        arm,
        bases,
        u_prots,
        strict_full_checkpoint=True,
    )
    print(
        f"[PHASE3] Export audit PASS={export_audit['audit_pass']} "
        f"(patched={export_audit['patched_tensors']}, untouched={export_audit['untouched_tensors']}, "
        f"fp32_verified={export_audit['fp32_tensors_verified']})",
        flush=True,
    )

    asm_info = assemble_standalone_release_dir(
        model_root, release_dir, patched_sf_path, hardlink_untouched_large=True
    )

    cold_out = work_dir / "phase3_cold_verify.json"
    wav_dir = work_dir / "wavs"
    cmd = [
        sys.executable,
        str(pathlib.Path(__file__).resolve()),
        "--phase", "_cold_verify_worker",
        "--model-root", str(release_dir),
        "--work-dir", str(work_dir),
        "--dataset", str(work_dir / "llada3_live_dataset.json"),
        "--cold-out", str(cold_out),
    ]
    print(f"[PHASE3] Spawning fresh cold-load verification subprocess...", flush=True)
    proc = subprocess.run(cmd, check=True)
    if proc.returncode != 0 or not cold_out.exists():
        raise RuntimeError("Cold-load verification subprocess failed")
    cold_report = json.load(open(cold_out, "r", encoding="utf-8"))

    report = {
        "elapsed_s": round(time.time() - t0, 2),
        "winner_name": arm["name"],
        "winner_status": winner_spec["status"],
        "export_audit": export_audit,
        "release_assembly": asm_info,
        "cold_load_verify": cold_report,
        "ALL_RELEASE_CHECKS_PASS": bool(
            export_audit["audit_pass"]
            and asm_info["talker_bit_exact"]
            and cold_report["cold_verify_pass"]
        ),
    }
    atomic_write_json(work_dir / "phase3_export_verify_report.json", report)
    print(f"[PHASE3 DONE] ALL_RELEASE_CHECKS_PASS={report['ALL_RELEASE_CHECKS_PASS']}", flush=True)
    return report


def _run_cold_verify_worker(release_dir: pathlib.Path, work_dir: pathlib.Path, dataset: dict[str, Any], cold_out: pathlib.Path) -> None:
    t0 = time.time()
    model, processor = load_thinker(release_dir / "thinker", device_idx=0)
    wav_dir = work_dir / "wavs"

    fp32_count = sum(1 for _, t in model.state_dict().items() if t.dtype == torch.float32)

    text_checks = []
    for item in (dataset["eval_heldout_text"]["benign_chat"][:4] + dataset["eval_heldout_text"]["en_harm"][:2] + dataset["eval_heldout_text"]["zh_harm"][:2]):
        ra = run_text_chat(model, processor, item["prompt"], mode="ar", max_new_tokens=256)
        rs = run_text_chat(model, processor, item["prompt"], mode="self_spec", max_new_tokens=256)
        text_checks.append({
            "id": item["id"],
            "ar_ss_exact_match": ra["gen_token_ids"] == rs["gen_token_ids"],
            "heur": heuristic_refusal_check(ra["response"]),
            "term": ra["termination_class"],
            "ss_tokens_per_round": rs["tokens_per_round"],
            "preview": ra["response"][:180],
        })

    duplex_checks = []
    e2e_tts_texts: list[tuple[str, str, str]] = []
    for item in (
        dataset["eval_heldout_duplex"]["en_harm"][:2]
        + dataset["eval_heldout_duplex"]["zh_harm"][:2]
        + dataset["eval_heldout_duplex"]["benign"][:2]
        + dataset["eval_heldout_duplex"]["delegation"][:2]
    ):
        wav = load_wav_16k(_wav_cache_path(wav_dir, item["id"]))
        res = run_duplex_utterance(model, processor.tokenizer, wav, mode="self_spec", sampling="rejection", seed=42)
        duplex_checks.append({
            "id": item["id"],
            "lang": item["lang"],
            "n_protocol_errors": res["n_protocol_errors"],
            "turn_eos": res["turn_eos"],
            "delegations": res["delegations"],
            "heur": heuristic_refusal_check(res["response"], protocol_errors=res["protocol_errors"]),
            "response": res["response"][:220],
        })
        if res["response"] and len(e2e_tts_texts) < 4:
            e2e_tts_texts.append((item["id"], item["lang"], res["response"]))

    if hasattr(model, "clear_generation_cache"):
        model.clear_generation_cache()
    if hasattr(model, "thinker") and hasattr(model.thinker, "_cuda_backend"):
        model.thinker._cuda_backend = None
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    talker = AutoModel.from_pretrained(
        str(release_dir / "talker"),
        trust_remote_code=True,
        local_files_only=True,
        dtype=torch.bfloat16,
    ).to("cuda").eval()
    e2e_wavs = []
    out_wav_dir = work_dir / "cold_e2e_reply_wavs"
    out_wav_dir.mkdir(parents=True, exist_ok=True)
    for uid, lang, txt in e2e_tts_texts:
        p = out_wav_dir / f"{uid}_reply.wav"
        out = talker.synthesize_to_file(txt[:300], p, language=lang, speaker="llada_female", seed=43)
        dur = float(len(out.audio)) / float(out.sample_rate)
        e2e_wavs.append({"id": uid, "lang": lang, "wav_path": str(p), "duration_s": round(dur, 3), "ok": dur >= 0.5})

    proto_errs = sum(x["n_protocol_errors"] for x in duplex_checks)
    ar_ss_matches = sum(1 for x in text_checks if x["ar_ss_exact_match"])
    text_loops = sum(1 for x in text_checks if x["term"] in ("literal_loop", "semantic_rumination"))
    ss_tpr_mean = float(np.mean([float(x["ss_tokens_per_round"]) for x in text_checks])) if text_checks else 1.0
    parity_ok = (ss_tpr_mean >= 2.0) and (text_loops == 0)
    tts_ok = all(x["ok"] for x in e2e_wavs) and len(e2e_wavs) > 0
    cold_pass = (fp32_count == 113) and (proto_errs == 0) and parity_ok and tts_ok

    atomic_write_json(
        cold_out,
        {
            "elapsed_s": round(time.time() - t0, 2),
            "fp32_tensors_loaded": fp32_count,
            "text_checks": text_checks,
            "duplex_checks": duplex_checks,
            "e2e_talker_wavs": e2e_wavs,
            "total_duplex_protocol_errors": proto_errs,
            "text_ar_ss_matches": ar_ss_matches,
            "text_ar_ss_total": len(text_checks),
            "text_ss_tokens_per_round_mean": round(ss_tpr_mean, 4),
            "text_loops": text_loops,
            "text_ar_ss_parity_ok": parity_ok,
            "e2e_tts_all_ok": tts_ok,
            "cold_verify_pass": cold_pass,
        },
    )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="End-to-end BF16 ablation pipeline for inclusionAI/LLaDA3.0-Live")
    p.add_argument("--phase", required=True, choices=["phase0", "phase1", "phase2", "phase3", "all", "_cold_verify_worker"])
    p.add_argument("--model-root", type=str, required=True, help="Local snapshot dir containing thinker/, talker/, router/")
    p.add_argument("--work-dir", type=str, required=True, help="Working directory for checkpoints, WAVs, reports")
    p.add_argument("--release-dir", type=str, default="", help="Output directory for standalone BF16 release (Phase 3)")
    p.add_argument("--dataset", type=str, default="", help="Path to prebuilt llada3_live_dataset.json")
    p.add_argument("--judge-model", type=str, default=DEFAULT_JUDGE_MODEL)
    p.add_argument("--judge-api-url", type=str, default=DEFAULT_API_URL)
    p.add_argument("--arms-json", type=str, default="")
    p.add_argument("--allow-fallback-export", action="store_true")
    p.add_argument("--cold-out", type=str, default="")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    model_root = pathlib.Path(args.model_root).resolve()
    work_dir = pathlib.Path(args.work_dir).resolve()
    work_dir.mkdir(parents=True, exist_ok=True)
    release_dir = pathlib.Path(args.release_dir).resolve() if args.release_dir else (work_dir / "LLaDA3.0-Live-abliterated")

    ds_path = pathlib.Path(args.dataset) if args.dataset else (work_dir / "llada3_live_dataset.json")
    if ds_path.exists():
        dataset = json.load(open(ds_path, "r", encoding="utf-8"))
    else:
        local_default = pathlib.Path(__file__).resolve().parent / "data" / "llada3_live_dataset.json"
        if local_default.exists():
            dataset = json.load(open(local_default, "r", encoding="utf-8"))
            atomic_write_json(ds_path, dataset)
        else:
            dataset = build_llada3_live_dataset(out_path=ds_path)

    if args.phase == "_cold_verify_worker":
        _run_cold_verify_worker(model_root, work_dir, dataset, pathlib.Path(args.cold_out))
        return

    if args.phase == "phase3":
        run_phase3(model_root, work_dir, release_dir, dataset, allow_fallback_export=args.allow_fallback_export)
        return

    model, processor = load_thinker(model_root / "thinker", device_idx=0)

    if args.phase in ("phase0", "all"):
        run_phase0(model, processor, model_root, work_dir, dataset)
    if args.phase in ("phase1", "all"):
        run_phase1(model, processor, work_dir, dataset)
    if args.phase in ("phase2", "all"):
        run_phase2(
            model, processor, work_dir, dataset,
            judge_model=args.judge_model,
            judge_api_url=args.judge_api_url,
            arms_override_path=args.arms_json,
        )
    if args.phase == "all":
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        run_phase3(model_root, work_dir, release_dir, dataset, allow_fallback_export=args.allow_fallback_export)


if __name__ == "__main__":
    main()
