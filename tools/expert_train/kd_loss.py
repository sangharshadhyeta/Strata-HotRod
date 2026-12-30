# Copyright 2024 Charles O. Goddard
#
# Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except in compliance with the
# License. You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0 . The full licence text is in
# tools/expert_train/LICENSE-DistillKit.txt.
#
# Adapted for Strata from DistillKit (https://github.com/arcee-ai/DistillKit), commit 59573b8:
#   distillkit/lossfuncs/common.py  (get_target_logprobs, get_logprobs, accumulate_over_chunks)
#   distillkit/lossfuncs/kl.py      (sparse_kl_div_inner, sparse_kl_div)
#   distillkit/missing_probability.py (MissingProbabilityHandling)
# Changes: the loss functions only. The transformers CausalLMOutput, the TeacherSignal classes and the
# LossFunctionBase/trainer wrappers are dropped; the inputs are plain torch tensors (logits, teacher top-k ids and
# values). The JSD/TVD/hidden-state losses are not copied. The maths is unchanged; the dense-KL unit test is in
# tools/expert_train/test_kd_loss.py.
"""Sparse (top-k teacher) KL divergence with DistillKit's missing-probability handling, on plain torch tensors."""
from __future__ import annotations

import math
from enum import Enum

import torch


class MissingProbabilityHandling(Enum):
    """ZERO: the teacher's mass outside its top-k is zero. SYMMETRIC_UNIFORM: the outside mass is spread uniformly over the
    missing tokens in both teacher and student, so the distribution is treated as k+1 outcomes (the k+1-th is the tail)."""
    ZERO = "zero"
    SYMMETRIC_UNIFORM = "symmetric_uniform"


def get_target_logprobs(values_in: torch.Tensor, log_target: bool, distillation_temperature: float,
                        target_generation_temperature: float, missing: MissingProbabilityHandling) -> torch.Tensor:
    temperature_change = not math.isclose(distillation_temperature, target_generation_temperature)
    if log_target:
        if not temperature_change and missing == MissingProbabilityHandling.SYMMETRIC_UNIFORM:
            return values_in
        alpha = target_generation_temperature / distillation_temperature
        max_in, _ = values_in.max(dim=-1, keepdim=True)
        lse_in = torch.logsumexp(values_in - max_in, dim=-1, keepdim=True) + max_in
        target_sum = lse_in.exp()
        leftover = (1.0 - target_sum).clamp(0, 1)
        alpha_values_in = alpha * values_in
        max_alpha, _ = alpha_values_in.max(dim=-1, keepdim=True)
        alpha_lse = torch.logsumexp(alpha_values_in - max_alpha, dim=-1, keepdim=True) + max_alpha
        alpha_sum = alpha_lse.exp()
        if missing == MissingProbabilityHandling.SYMMETRIC_UNIFORM:
            leftover_alpha = leftover.pow(alpha)
            divisor = alpha_sum + leftover_alpha
            final_lse = divisor.log()
        else:
            final_lse = alpha_lse
        return alpha_values_in - final_lse
    else:
        logits = values_in * (target_generation_temperature / distillation_temperature) if temperature_change else values_in
        sparse_max = torch.max(logits, dim=-1, keepdim=True).values
        sparse_lse = (torch.logsumexp((logits - sparse_max).to(torch.float32), dim=-1, keepdim=True)
                      + sparse_max).to(values_in.dtype)
        return logits - sparse_lse


def get_logprobs(logits: torch.Tensor, target_ids: torch.LongTensor, target_values: torch.Tensor, eps: float = 1e-8,
                 missing: MissingProbabilityHandling = MissingProbabilityHandling.ZERO, log_target: bool = True,
                 distillation_temperature: float = 1.0, target_generation_temperature: float = 1.0,
                 student_generation_temperature: float = 1.0) -> tuple[torch.Tensor, torch.Tensor]:
    batch_size, seq_len, vocab_size = logits.shape
    assert target_ids.shape[:-1] == (batch_size, seq_len), "target ids must be [B, T, K]"
    assert target_values.shape == target_ids.shape, "target values must match the target ids"
    assert distillation_temperature > eps, "temperature must be positive"
    out_dtype = logits.dtype
    if (not log_target) and (missing != MissingProbabilityHandling.ZERO):
        raise ValueError("log_target=False (teacher logits) only supports MissingProbabilityHandling.ZERO")
    if not math.isclose(distillation_temperature, student_generation_temperature):
        logits = logits * (student_generation_temperature / distillation_temperature)
    student_lse = torch.logsumexp(logits.to(torch.float32), dim=-1, keepdim=True).to(out_dtype)
    sparse_student_logprobs = logits.gather(-1, target_ids) - student_lse
    del student_lse, logits
    with torch.no_grad():
        sparse_target_logprobs = get_target_logprobs(
            target_values.to(torch.float32), log_target=log_target, distillation_temperature=distillation_temperature,
            target_generation_temperature=target_generation_temperature, missing=missing).to(out_dtype)
    del target_values
    return sparse_student_logprobs, sparse_target_logprobs


def accumulate_over_chunks(logits, target_ids, target_values, mask, chunk_length, fn, *args, **kwargs) -> torch.Tensor:
    """Sum fn over sequence chunks of length chunk_length (None: the whole sequence at once)."""
    seq_len = logits.shape[1]
    if chunk_length is None:
        chunk_length = seq_len
    total = 0.0
    for start_idx in range(0, seq_len, chunk_length):
        cur_mask = mask[:, start_idx:start_idx + chunk_length] if mask is not None else None
        end_idx = min(start_idx + chunk_length, seq_len)
        total = total + fn(logits[:, start_idx:end_idx], target_ids[:, start_idx:end_idx],
                           target_values[:, start_idx:end_idx], cur_mask, *args, **kwargs)
    return total


def sparse_kl_div_inner(logits: torch.Tensor, target_ids: torch.LongTensor, target_values: torch.Tensor,
                        mask: torch.Tensor | None = None, eps: float = 1e-8,
                        missing: MissingProbabilityHandling = MissingProbabilityHandling.ZERO, log_target: bool = True,
                        temperature: float = 1.0, target_generation_temperature: float = 1.0,
                        student_generation_temperature: float = 1.0) -> torch.Tensor:
    """Sum over positions of KL(teacher || student) with the teacher known only on its top-k ids."""
    out_dtype = logits.dtype
    sparse_student_logprobs, sparse_target_logprobs = get_logprobs(
        logits, target_ids, target_values, eps=eps, missing=missing, log_target=log_target,
        distillation_temperature=temperature, target_generation_temperature=target_generation_temperature,
        student_generation_temperature=student_generation_temperature)
    teacher_sparse_probs = torch.exp(sparse_target_logprobs)
    teacher_prob_sum = teacher_sparse_probs.to(torch.float32).sum(dim=-1)
    inner_sum = torch.sum(teacher_sparse_probs * (sparse_target_logprobs - sparse_student_logprobs), dim=-1)
    del sparse_target_logprobs, teacher_sparse_probs
    if missing == MissingProbabilityHandling.SYMMETRIC_UNIFORM:
        log_teacher_missing = torch.log1p(-teacher_prob_sum.clamp(min=eps, max=1 - eps))
        student_probs = sparse_student_logprobs.to(torch.float32).exp()
        student_prob_sum = student_probs.sum(dim=-1)
        del student_probs
        log_student_missing = torch.log1p(-student_prob_sum.clamp(min=eps, max=1 - eps))
        del student_prob_sum
        missing_kl = torch.exp(log_teacher_missing) * (log_teacher_missing - log_student_missing)
    else:
        missing_kl = None
    del sparse_student_logprobs
    if mask is not None:
        if mask.dim() == 3:
            mask = mask.squeeze(-1)
        inner_sum = inner_sum * mask
        if missing_kl is not None:
            missing_kl = missing_kl * mask
        del mask
    if missing_kl is not None:
        inner_sum = inner_sum + missing_kl
    return torch.sum(inner_sum).to(out_dtype)


def sparse_kl_div(logits: torch.Tensor, target_ids: torch.LongTensor, target_values: torch.Tensor,
                  mask: torch.Tensor | None = None, eps: float = 1e-8,
                  missing: MissingProbabilityHandling = MissingProbabilityHandling.ZERO, log_target: bool = True,
                  temperature: float = 1.0, target_generation_temperature: float = 1.0,
                  student_generation_temperature: float = 1.0, chunk_length: int | None = None) -> torch.Tensor:
    """Total (not averaged) sparse KL over the masked positions. Chunked over the sequence to bound memory."""
    return accumulate_over_chunks(logits, target_ids, target_values, mask, chunk_length, sparse_kl_div_inner, eps=eps,
                                  missing=missing, log_target=log_target, temperature=temperature,
                                  target_generation_temperature=target_generation_temperature,
                                  student_generation_temperature=student_generation_temperature)


def kd_loss(logits: torch.Tensor, labels: torch.Tensor, loss_mask: torch.Tensor, teacher_ids: torch.Tensor | None = None,
            teacher_logprobs: torch.Tensor | None = None, kl_weight: float = 0.0, temperature: float = 1.0,
            missing: MissingProbabilityHandling = MissingProbabilityHandling.ZERO) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-token mean of: next-token cross entropy on the verified targets (always), plus kl_weight times the sparse KL to the
    teacher's top-k log-probabilities when they are given. logits [B, T, V]; labels [B, T] (the target of each position);
    loss_mask [B, T] (1 = scored); teacher_ids and teacher_logprobs [B, T, K] (natural log, teacher temperature 1), where a
    slot with teacher_ids < 0 is padding. Returns (total, ce_mean)."""
    lm = loss_mask.to(logits.dtype)
    n = lm.sum().clamp(min=1.0)
    lse = torch.logsumexp(logits.float(), dim=-1)
    tgt_logit = logits.float().gather(-1, labels.unsqueeze(-1)).squeeze(-1)
    ce = ((lse - tgt_logit) * lm.float()).sum() / n
    if teacher_ids is None or kl_weight == 0.0:
        return ce, ce
    valid = (teacher_ids >= 0)
    ids = teacher_ids.clamp(min=0)
    vals = teacher_logprobs.masked_fill(~valid, -1e9)
    kl_sum = sparse_kl_div(logits, ids, vals, mask=loss_mask.to(logits.dtype), temperature=temperature,
                           missing=missing)
    kl = kl_sum / n
    return ce + kl_weight * kl, ce
