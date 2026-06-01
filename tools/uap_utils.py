# tools/uap_utils.py
import os
from typing import Dict, List, Tuple, Optional

import numpy as np
import torch
import torch.nn.functional as F


def levenshtein_distance(a: str, b: str) -> int:
    n, m = len(a), len(b)
    if n == 0:
        return m
    if m == 0:
        return n

    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        dp[i][0] = i
    for j in range(m + 1):
        dp[0][j] = j

    for i in range(1, n + 1):
        ca = a[i - 1]
        for j in range(1, m + 1):
            cb = b[j - 1]
            cost = 0 if ca == cb else 1
            dp[i][j] = min(
                dp[i - 1][j] + 1,      # delete
                dp[i][j - 1] + 1,      # insert
                dp[i - 1][j - 1] + cost  # replace
            )
    return dp[n][m]


def calc_cer(pred: str, gt: str) -> float:
    if len(gt) == 0:
        return 0.0 if len(pred) == 0 else 1.0
    return levenshtein_distance(pred, gt) / len(gt)


def load_word_dictionary(dict_path: str) -> Tuple[List[str], set]:
    words = []
    with open(dict_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith("#"):
                continue
            # "word" 또는 "word freq" 모두 허용
            word = line.split()[0]
            if word:
                words.append(word)
    return words, set(words)


def build_case_insensitive_lexicon(words: List[str]) -> Tuple[List[str], set, Dict[str, List[str]]]:
    """
    Build a case-insensitive lexicon view while keeping original-case variants.

    Returns:
      - folded_words: unique lowercased word list for lookup / ED search
      - folded_set: set(folded_words)
      - variants_map: lowercased word -> original dictionary variants
    """
    variants_map: Dict[str, List[str]] = {}

    for word in words:
        folded = word.lower()
        if folded not in variants_map:
            variants_map[folded] = []
        if word not in variants_map[folded]:
            variants_map[folded].append(word)

    folded_words = list(variants_map.keys())
    return folded_words, set(folded_words), variants_map


def apply_case_pattern(text: str, reference: str) -> str:
    """
    Project `text` onto a simple case pattern derived from `reference`.
    """
    if not text:
        return text
    if not reference:
        return text
    if reference.islower():
        return text.lower()
    if reference.isupper():
        return text.upper()
    if len(reference) > 1 and reference[0].isupper() and reference[1:].islower():
        return text.capitalize()
    return text


def expand_case_insensitive_candidates(candidates_folded: List[str],
                                       reference_pred: str,
                                       variants_map: Dict[str, List[str]]) -> List[str]:
    """
    Expand lowercased candidate forms back to actual-case variants for rescoring.

    This keeps any original dictionary variants and also adds a baseline-pattern
    projection so case-insensitive lookup does not force lowercase output.
    """
    out = []
    seen = set()

    for folded in candidates_folded:
        originals = variants_map.get(folded, [])
        restored = apply_case_pattern(folded, reference_pred)

        for cand in originals + [restored]:
            if cand and cand not in seen:
                seen.add(cand)
                out.append(cand)

    return out


def load_gt_file(gt_path: str) -> dict:
    gt_dict = {}
    with open(gt_path, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue

            if "\t" in line:
                parts = line.split("\t", 1)
            elif "," in line:
                parts = line.split(",", 1)
            else:
                raise ValueError(f"GT 형식 오류(line {line_no}): {line}")

            if len(parts) != 2:
                raise ValueError(f"GT 분리 실패(line {line_no}): {line}")

            name = parts[0].strip()
            text = parts[1].strip()
            gt_dict[name] = text
    return gt_dict


def custom_mean(x: np.ndarray) -> float:
    """EasyOCR 쪽에서 쓰던 confidence 방식 유지."""
    if len(x) == 0:
        return 0.0
    return float(x.prod() ** (2.0 / np.sqrt(len(x))))


def margin_threshold_for_len(length: int,
                             th_l4: float = 0.05,
                             th_l8: float = 0.03,
                             th_l9: float = 0.02) -> float:
    if length <= 4:
        return th_l4
    elif length <= 8:
        return th_l8
    else:
        return th_l9


def should_case_safe_pass(pred: str) -> bool:
    """
    Conservative guard for tokens where case / token shape regressions are common.

    When enabled, UAP routing will skip rescoring for:
    - tokens containing uppercase letters
    - punctuation-only tokens
    - mixed alnum/punctuation tokens such as abbreviations or contractions
    """
    if not pred:
        return False

    has_upper = any(ch.isupper() for ch in pred)
    has_alpha = any(ch.isalpha() for ch in pred)
    has_digit = any(ch.isdigit() for ch in pred)
    has_non_alnum = any(not ch.isalnum() for ch in pred)

    punct_only = has_non_alnum and not (has_alpha or has_digit)
    mixed_shape = has_non_alnum and (has_alpha or has_digit)
    return has_upper or punct_only or mixed_shape


def ctc_greedy_decode(indices_t: np.ndarray,
                      char_list: List[str],
                      blank_idx: int = 0) -> str:
    """
    CTC greedy decoding:
    - blank 제거
    - 연속 중복 collapse
    """
    out = []
    prev = None
    for idx in indices_t:
        idx = int(idx)

        if idx == blank_idx:
            prev = idx
            continue

        if idx != prev:
            if 0 <= idx < len(char_list):
                out.append(char_list[idx])

        prev = idx

    return "".join(out)


def collapse_ctc_best(values_t: np.ndarray,
                      indices_t: np.ndarray,
                      probs_tC: np.ndarray,
                      blank_idx: int = 0):
    """
    collapsed char 단위로
    - 각 문자 chunk의 최고 prob
    - 그 시점의 top1-top2 margin
    계산
    """
    chunk_prob = []
    chunk_margin = []

    last_idx = None
    best_prob = None
    best_t = None

    T = len(values_t)
    for t in range(T):
        idx = int(indices_t[t])
        p1 = float(values_t[t])

        if idx == blank_idx:
            if last_idx is not None:
                dist = probs_tC[best_t]
                top1 = float(dist.max())
                top2 = float(np.partition(dist, -2)[-2]) if dist.shape[0] >= 2 else 0.0
                margin = top1 - top2

                chunk_prob.append(float(best_prob))
                chunk_margin.append(float(margin))

                last_idx = None
                best_prob = None
                best_t = None
            continue

        if last_idx is None:
            last_idx = idx
            best_prob = p1
            best_t = t
            continue

        if idx == last_idx:
            if p1 > best_prob:
                best_prob = p1
                best_t = t
        else:
            dist = probs_tC[best_t]
            top1 = float(dist.max())
            top2 = float(np.partition(dist, -2)[-2]) if dist.shape[0] >= 2 else 0.0
            margin = top1 - top2

            chunk_prob.append(float(best_prob))
            chunk_margin.append(float(margin))

            last_idx = idx
            best_prob = p1
            best_t = t

    if last_idx is not None:
        dist = probs_tC[best_t]
        top1 = float(dist.max())
        top2 = float(np.partition(dist, -2)[-2]) if dist.shape[0] >= 2 else 0.0
        margin = top1 - top2

        chunk_prob.append(float(best_prob))
        chunk_margin.append(float(margin))

    if len(chunk_prob) == 0:
        return np.array([0.0], dtype=np.float32), np.array([0.0], dtype=np.float32)

    return np.array(chunk_prob, dtype=np.float32), np.array(chunk_margin, dtype=np.float32)


def route_uap(pred: str,
              char_probs: np.ndarray,
              char_margins: np.ndarray,
              dict_set: set,
              case_safe: bool = False,
              nlow_th: float = 0.92,
              margin_th_l4: float = 0.05,
              margin_th_l8: float = 0.03,
              margin_th_l9: float = 0.02):
    """
    논문 Algorithm 1에 맞춘 라우팅
    return:
      action: "PASS" or "RESCORE"
      used_ed: 0, 1, 2
      n_low
      margin_min
    """
    L = len(pred)
    n_low = int(np.sum(char_probs < nlow_th))
    margin_min = float(np.min(char_margins)) if len(char_margins) > 0 else 0.0
    margin_th = margin_threshold_for_len(L, margin_th_l4, margin_th_l8, margin_th_l9)
    in_dict = pred in dict_set

    if case_safe and should_case_safe_pass(pred):
        return "PASS_CASE_SAFE", 0, n_low, margin_min

    if in_dict:
        if (L <= 4) or (margin_min < margin_th):
            return "RESCORE", 1, n_low, margin_min
        else:
            return "PASS", 0, n_low, margin_min

    else:
        if (n_low == 0) and (margin_min >= margin_th):
            return "PASS", 0, n_low, margin_min
        elif (n_low == 0) and (margin_min < margin_th):
            return "RESCORE", 1, n_low, margin_min
        elif n_low == 1:
            return "RESCORE", 1, n_low, margin_min
        else:
            return "RESCORE", 2, n_low, margin_min


def generate_candidates(pred: str,
                        words: List[str],
                        max_ed: int = 1,
                        limit: int = 5000) -> List[str]:
    """
    가장 단순한 ED 기반 후보 생성
    사전이 아주 크면 느릴 수 있음
    """
    out = []
    pred_len = len(pred)

    for w in words:
        if abs(len(w) - pred_len) > max_ed:
            continue
        if levenshtein_distance(pred, w) <= max_ed:
            out.append(w)
            if len(out) >= limit:
                break

    return out


def encode_text_for_ctc(text: str,
                        char_to_idx: dict,
                        blank_idx: int = 0) -> Optional[List[int]]:
    tgt = []
    for ch in text:
        if ch not in char_to_idx:
            return None
        idx = char_to_idx[ch]
        if idx == blank_idx:
            return None
        tgt.append(idx)
    return tgt


def ctc_rescore_candidates(preds_TC: torch.Tensor,
                           candidates: List[str],
                           char_list: List[str],
                           blank_idx: int = 0,
                           input_is_probs: bool = False,
                           device: str = "cpu") -> Tuple[Optional[str], Optional[float]]:
    """
    score(w) = log P_ctc(w | x)

    `preds_TC` may be either raw logits or already-softmaxed probabilities.
    """
    if preds_TC is None or len(candidates) == 0:
        return None, None

    char_to_idx = {ch: i for i, ch in enumerate(char_list)}

    if input_is_probs:
        log_probs = preds_TC.clamp_min(1e-8).log().unsqueeze(1)  # [T,1,C]
    else:
        log_probs = F.log_softmax(preds_TC, dim=-1).unsqueeze(1)  # [T,1,C]
    T = log_probs.size(0)
    input_lengths = torch.tensor([T], dtype=torch.long, device=device)

    ctc = torch.nn.CTCLoss(blank=blank_idx, reduction="none", zero_infinity=True)

    best_word = None
    best_score = None

    for w in candidates:
        encoded = encode_text_for_ctc(w, char_to_idx, blank_idx=blank_idx)
        if encoded is None or len(encoded) == 0:
            continue

        targets = torch.tensor(encoded, dtype=torch.long, device=device)
        target_lengths = torch.tensor([len(encoded)], dtype=torch.long, device=device)

        loss = ctc(log_probs, targets, input_lengths, target_lengths)
        score = float((-loss).item())

        if best_score is None or score > best_score:
            best_score = score
            best_word = w

    return best_word, best_score
