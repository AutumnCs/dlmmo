from __future__ import annotations

import math
import re
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Sequence, Tuple

import torch
import torch.nn.functional as F


VIEW_NAMES = [
    "front",
    "front_left",
    "front_right",
    "rear",
    "rear_left",
    "rear_right",
]

STITCHED_VIEW_CELLS = {
    (0, 0): "front_left",
    (0, 1): "front",
    (0, 2): "front_right",
    (1, 0): "rear_right",
    (1, 1): "rear",
    (1, 2): "rear_left",
}

VISUAL_PRUNING_MODES = (
    "full",
    "fixed",
    "p2d_mainline_sixview",
)


@dataclass(frozen=True)
class VisualPruningConfig:
    mode: str = "full"
    fixed_keep_ratio: float = 1.0
    min_keep_ratio: float = 0.055
    max_keep_ratio: float = 0.13
    target_tokens_after: int = 0
    budget_center: float = 0.72
    budget_scale: float = 6.0
    relevance_temp: float = 0.03
    view_relevance_temp: float = 0.0
    min_tokens_per_patch: int = 1
    stitched_aspect_ratio: float = 8.0 / 3.0
    view_grid_rows: int = 2
    view_grid_cols: int = 3
    direction_prior_weight: float = 0.5
    selector_mode: str = "farway"
    farway_seed_ratio: float = 0.25


@dataclass
class VisualPruningDecision:
    mode: str
    total_keep_ratio: float
    total_keep_count: int
    tokens_before: int
    tokens_after: int
    per_patch_keep_counts: List[int]
    per_patch_keep_ratios: List[float]
    complexity_proxy: float
    patch_entropy: float
    patch_concentration: float
    direction_prior: Dict[str, float]
    direction_confidence: float
    referenced_views: List[str]
    view_keep_counts: List[int] = field(default_factory=list)
    view_keep_ratios: List[float] = field(default_factory=list)
    view_token_counts: List[int] = field(default_factory=list)
    view_probs: List[float] = field(default_factory=list)
    view_alloc_weights: List[float] = field(default_factory=list)
    view_floor_counts: List[int] = field(default_factory=list)
    view_spread_score: float | None = None
    patch_spread_score: float | None = None
    visual_dispersion: float | None = None
    cross_view_redundancy: float | None = None
    selector_mode: str | None = None

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


class QuestionCueExtractor:
    object_pattern = re.compile(r"<[co]\d+,(CAM_[A-Z_]+),([0-9.]+),([0-9.]+)>")
    camera_to_view = {
        "CAM_FRONT": "front",
        "CAM_FRONT_LEFT": "front_left",
        "CAM_FRONT_RIGHT": "front_right",
        "CAM_BACK": "rear",
        "CAM_BACK_LEFT": "rear_left",
        "CAM_BACK_RIGHT": "rear_right",
    }

    def normalize_question(self, question: str) -> str:
        text = question.replace("<image>", " ")
        text = re.sub(r"\s+", " ", text).strip()
        return text

    def question_stem(self, normalized_question: str) -> str:
        stem = re.split(
            r"\bchoose from the following answers only\b"
            r"|\bplease select the correct answer from the following options:"
            r"|\boptions?:\b",
            normalized_question,
            maxsplit=1,
            flags=re.I,
        )[0]
        return stem.strip()

    def extract_objects(self, question: str) -> List[Dict[str, object]]:
        objects: List[Dict[str, object]] = []
        for raw_cam, raw_x, raw_y in self.object_pattern.findall(question):
            objects.append(
                {
                    "camera": raw_cam,
                    "view": self.camera_to_view.get(raw_cam),
                    "x": float(raw_x),
                    "y": float(raw_y),
                }
            )
        return objects

    def infer_direction_prior(self, normalized_question: str) -> Tuple[Dict[str, float], float, List[str]]:
        objects = self.extract_objects(normalized_question)
        referenced = {obj["view"] for obj in objects if obj.get("view") in VIEW_NAMES}
        referenced_views = [name for name in VIEW_NAMES if name in referenced]
        if not referenced_views:
            uniform = 1.0 / len(VIEW_NAMES)
            return {name: uniform for name in VIEW_NAMES}, 0.0, referenced_views
        hit_counts = {name: 0.0 for name in VIEW_NAMES}
        for view in referenced_views:
            hit_counts[view] += 1.0
        total_hits = sum(hit_counts.values())
        return {name: hit_counts[name] / total_hits for name in VIEW_NAMES}, 1.0, referenced_views


def _shannon_entropy(probs: torch.Tensor) -> torch.Tensor:
    probs = probs.clamp_min(1e-8)
    return -(probs * probs.log()).sum()


def _normalized_hhi(probs: torch.Tensor) -> torch.Tensor:
    num_items = probs.numel()
    if num_items <= 1:
        return torch.ones((), device=probs.device, dtype=probs.dtype)
    hhi = (probs * probs).sum()
    min_hhi = 1.0 / num_items
    return (hhi - min_hhi) / (1.0 - min_hhi)


def _topk_mean(scores: torch.Tensor, k: int) -> torch.Tensor:
    topk = min(k, scores.numel())
    if topk <= 0:
        return scores.mean()
    return torch.topk(scores, k=topk).values.mean()


def _mean_tensors(*values: torch.Tensor) -> torch.Tensor:
    return torch.stack(values, dim=0).mean(dim=0)


def _patch_focus_summary(scores: torch.Tensor) -> torch.Tensor:
    topk = max(1, round(math.sqrt(scores.numel())))
    return _mean_tensors(_topk_mean(scores, topk), scores.max())


def _allocate_counts_with_absolute_floor(
    total_keep_count: int,
    weights: torch.Tensor,
    capacities: Sequence[int],
    floor_count: int,
) -> Tuple[List[int], List[int], List[float]]:
    num_views = len(capacities)
    total_keep_count = max(0, min(int(total_keep_count), int(sum(capacities))))
    if total_keep_count <= 0:
        return [0] * num_views, [0] * num_views, [1.0 / num_views] * num_views

    weights = weights.float().clamp_min(0.0)
    if float(weights.sum()) <= 0.0:
        weights = torch.ones_like(weights)
    weights = weights / weights.sum().clamp_min(1e-6)

    floor_count = max(0, int(floor_count))
    floor_counts = [min(int(cap), floor_count) for cap in capacities]
    floor_total = sum(floor_counts)
    if total_keep_count <= floor_total:
        counts = [0] * num_views
        remaining = total_keep_count
        order = sorted(range(num_views), key=lambda idx: float(weights[idx]), reverse=True)
        while remaining > 0:
            progressed = False
            for idx in order:
                if remaining <= 0:
                    break
                if counts[idx] >= floor_counts[idx]:
                    continue
                counts[idx] += 1
                remaining -= 1
                progressed = True
            if not progressed:
                break
        return counts, [min(count, floor) for count, floor in zip(counts, floor_counts)], [float(x) for x in weights]

    counts = floor_counts[:]
    residual = total_keep_count - sum(counts)
    while residual > 0:
        remaining_capacity = torch.tensor(
            [max(0, int(cap) - count) for cap, count in zip(capacities, counts)],
            device=weights.device,
            dtype=weights.dtype,
        )
        if float(remaining_capacity.sum()) <= 0.0:
            break
        masked_weights = weights * (remaining_capacity > 0).float()
        if float(masked_weights.sum()) <= 0.0:
            masked_weights = (remaining_capacity > 0).float()
        masked_weights = masked_weights / masked_weights.sum().clamp_min(1e-6)

        raw = masked_weights * residual
        extra = torch.floor(raw).long()
        added = 0
        for idx in range(num_views):
            add = min(int(extra[idx].item()), int(remaining_capacity[idx].item()))
            counts[idx] += add
            added += add
        residual -= added

        if residual <= 0:
            break
        fractional = raw - extra.float()
        order = torch.argsort(fractional, descending=True).tolist()
        progressed = False
        for idx in order:
            if residual <= 0:
                break
            if counts[idx] >= int(capacities[idx]):
                continue
            counts[idx] += 1
            residual -= 1
            progressed = True
        if not progressed:
            break

    return counts, floor_counts, [float(x) for x in weights]


def _get_token_embeds(text: str, tokenizer, language_model, device: torch.device) -> torch.Tensor:
    input_ids = tokenizer(text, return_tensors="pt", add_special_tokens=True).input_ids.to(device)
    return language_model.get_input_embeddings()(input_ids)[0].float()


def _text_anchor(question: str, tokenizer, language_model, device: torch.device) -> torch.Tensor:
    extractor = QuestionCueExtractor()
    normalized = extractor.normalize_question(question)
    stem = extractor.question_stem(normalized) or normalized
    token_embeds = _get_token_embeds(stem, tokenizer, language_model, device)
    token_weights = token_embeds.norm(dim=1).clamp_min(1e-6)
    pooled = (token_embeds * token_weights.unsqueeze(1)).sum(dim=0) / token_weights.sum()
    return F.normalize(pooled, dim=0)


def _build_anchor_specs(normalized_question: str, referenced_views: Sequence[str]) -> List[Tuple[str, float]]:
    extractor = QuestionCueExtractor()
    primary_text = extractor.question_stem(normalized_question) or normalized_question
    auxiliary_texts: List[str] = []
    if referenced_views:
        view_phrase = ", ".join(view.replace("_", " ") for view in referenced_views)
        auxiliary_texts.append(f"camera views: {view_phrase}")
    texts = [primary_text] + [text for text in auxiliary_texts if text and text != primary_text]
    weight = 1.0 / len(texts)
    return [(text, weight) for text in texts]


def _visual_soft_text_anchor(
    text: str,
    tokenizer,
    language_model,
    device: torch.device,
    visual_summary: torch.Tensor,
) -> torch.Tensor:
    token_embeds = _get_token_embeds(text, tokenizer, language_model, device)
    token_weights = token_embeds.norm(dim=1).clamp_min(1e-6)
    token_scores = F.cosine_similarity(token_embeds, visual_summary.unsqueeze(0).float(), dim=1)
    centered_scores = token_scores - token_scores.mean()
    score_scale = centered_scores.std(unbiased=False).clamp_min(1e-6)
    relevance_weights = torch.sigmoid(centered_scores / score_scale)
    fused_weights = (token_weights * relevance_weights).clamp_min(1e-6)
    pooled = (token_embeds * fused_weights.unsqueeze(1)).sum(dim=0) / fused_weights.sum()
    return F.normalize(pooled, dim=0)


def _resolve_keep_ratio(mode: str, config: VisualPruningConfig, complexity_proxy: torch.Tensor) -> float:
    if mode == "fixed":
        return float(max(0.0, min(1.0, config.fixed_keep_ratio)))
    if mode != "p2d_mainline_sixview":
        raise ValueError(f"Unsupported visual pruning mode: {mode}")
    budget_position = torch.sigmoid(config.budget_scale * (complexity_proxy - config.budget_center))
    keep_ratio = config.min_keep_ratio + (config.max_keep_ratio - config.min_keep_ratio) * budget_position
    return float(keep_ratio.clamp(0.0, 1.0))


def _resolve_total_keep_count(
    mode: str,
    config: VisualPruningConfig,
    complexity_proxy: torch.Tensor,
    tokens_before: int,
    minimum: int,
) -> int:
    if config.target_tokens_after and config.target_tokens_after > 0:
        return max(int(minimum), min(int(tokens_before), int(config.target_tokens_after)))
    keep_ratio = _resolve_keep_ratio(mode, config, complexity_proxy)
    return max(int(minimum), min(int(tokens_before), round(keep_ratio * tokens_before)))


def _infer_dynamic_grid(num_patches: int, stitched_aspect_ratio: float) -> Tuple[int, int, bool]:
    candidates: List[Tuple[float, int, int, bool]] = []
    for has_thumbnail in (False, True):
        grid_patches = num_patches - int(has_thumbnail)
        if grid_patches <= 0:
            continue
        for rows in range(1, grid_patches + 1):
            if grid_patches % rows != 0:
                continue
            cols = grid_patches // rows
            if cols < rows:
                continue
            diff = abs((cols / rows) - stitched_aspect_ratio)
            candidates.append((diff, cols, rows, has_thumbnail))
    if not candidates:
        return 1, max(1, num_patches), False
    _, cols, rows, has_thumbnail = min(candidates, key=lambda item: item[0])
    return cols, rows, has_thumbnail


def _stitched_view_for_xy(x: torch.Tensor, y: torch.Tensor, rows: int, cols: int) -> torch.Tensor:
    view_col = torch.clamp((x * cols).long(), min=0, max=cols - 1)
    view_row = torch.clamp((y * rows).long(), min=0, max=rows - 1)
    view_ids = torch.empty_like(view_col)
    for view_idx, view_name in enumerate(VIEW_NAMES):
        target_cells = [cell for cell, name in STITCHED_VIEW_CELLS.items() if name == view_name]
        mask = torch.zeros_like(view_col, dtype=torch.bool)
        for row, col in target_cells:
            mask |= (view_row == row) & (view_col == col)
        view_ids[mask] = view_idx
    return view_ids


def _build_stitched_token_view_ids(
    num_patches: int,
    tokens_per_patch: int,
    config: VisualPruningConfig,
    device: torch.device,
) -> torch.Tensor:
    token_side = int(round(math.sqrt(tokens_per_patch)))
    if token_side * token_side != tokens_per_patch:
        token_side = tokens_per_patch
    grid_cols, grid_rows, has_thumbnail = _infer_dynamic_grid(num_patches, config.stitched_aspect_ratio)
    regular_patches = num_patches - int(has_thumbnail)
    all_view_ids: List[torch.Tensor] = []

    if token_side == tokens_per_patch:
        local_x = (torch.arange(tokens_per_patch, device=device, dtype=torch.float32) + 0.5) / tokens_per_patch
        local_y = torch.full_like(local_x, 0.5)
    else:
        yy, xx = torch.meshgrid(
            torch.arange(token_side, device=device, dtype=torch.float32),
            torch.arange(token_side, device=device, dtype=torch.float32),
            indexing="ij",
        )
        local_x = ((xx.reshape(-1) + 0.5) / token_side).float()
        local_y = ((yy.reshape(-1) + 0.5) / token_side).float()

    for patch_idx in range(regular_patches):
        patch_col = patch_idx % grid_cols
        patch_row = patch_idx // grid_cols
        x = (patch_col + local_x) / grid_cols
        y = (patch_row + local_y) / grid_rows
        all_view_ids.append(_stitched_view_for_xy(x, y, config.view_grid_rows, config.view_grid_cols))

    if has_thumbnail:
        all_view_ids.append(_stitched_view_for_xy(local_x, local_y, config.view_grid_rows, config.view_grid_cols))

    return torch.cat(all_view_ids, dim=0)


def _compute_visual_dispersion(norm_view_tokens: List[torch.Tensor], pooled_views: List[torch.Tensor]) -> torch.Tensor:
    values = []
    for norm_tokens, pooled in zip(norm_view_tokens, pooled_views):
        if norm_tokens.numel() == 0:
            continue
        values.append(1.0 - (norm_tokens @ pooled).mean())
    if not values:
        return torch.zeros((), device=pooled_views[0].device, dtype=pooled_views[0].dtype)
    return torch.stack(values).mean()


def _compute_cross_view_redundancy(pooled_views: List[torch.Tensor]) -> torch.Tensor:
    if len(pooled_views) <= 1:
        return torch.zeros((), device=pooled_views[0].device, dtype=pooled_views[0].dtype)
    matrix = torch.stack(pooled_views, dim=0)
    similarity = matrix @ matrix.T
    upper = torch.triu_indices(len(pooled_views), len(pooled_views), offset=1, device=similarity.device)
    return (1.0 - similarity[upper[0], upper[1]].mean()).clamp(0.0, 1.0)


def _select_farway(features: torch.Tensor, scores: torch.Tensor, keep_count: int, config: VisualPruningConfig) -> torch.Tensor:
    if keep_count <= 0:
        return torch.empty(0, dtype=torch.long, device=features.device)
    if keep_count >= features.shape[0]:
        return torch.arange(features.shape[0], device=features.device)
    if config.selector_mode == "topk":
        return torch.topk(scores, k=keep_count).indices.sort().values
    if config.selector_mode != "farway":
        raise ValueError(f"Unsupported selector_mode: {config.selector_mode}")

    seed_count = max(1, min(keep_count, round(keep_count * config.farway_seed_ratio)))
    selected = torch.topk(scores, k=seed_count).indices.tolist()
    selected_set = set(selected)
    norm_features = F.normalize(features.float(), dim=1)
    min_distance = torch.full((features.shape[0],), float("inf"), device=features.device)

    for idx in selected:
        distance = 1.0 - (norm_features @ norm_features[idx])
        min_distance = torch.minimum(min_distance, distance)

    while len(selected) < keep_count:
        candidate_scores = min_distance.clone()
        if selected:
            candidate_scores[torch.tensor(selected, device=features.device)] = -float("inf")
        next_idx = int(torch.argmax(candidate_scores).item())
        if next_idx in selected_set:
            break
        selected.append(next_idx)
        selected_set.add(next_idx)
        distance = 1.0 - (norm_features @ norm_features[next_idx])
        min_distance = torch.minimum(min_distance, distance)

    return torch.tensor(selected, device=features.device, dtype=torch.long).sort().values


def _decision_for_full(visual_features: torch.Tensor) -> Tuple[torch.Tensor, VisualPruningDecision]:
    tokens_before = int(visual_features.shape[0] * visual_features.shape[1])
    decision = VisualPruningDecision(
        mode="full",
        total_keep_ratio=1.0,
        total_keep_count=tokens_before,
        tokens_before=tokens_before,
        tokens_after=tokens_before,
        per_patch_keep_counts=[int(visual_features.shape[1])] * int(visual_features.shape[0]),
        per_patch_keep_ratios=[1.0] * int(visual_features.shape[0]),
        complexity_proxy=1.0,
        patch_entropy=1.0,
        patch_concentration=0.0,
        direction_prior={name: 1.0 / len(VIEW_NAMES) for name in VIEW_NAMES},
        direction_confidence=0.0,
        referenced_views=[],
        view_keep_counts=[],
        view_keep_ratios=[],
        view_token_counts=[],
        view_probs=[],
    )
    return visual_features.reshape(tokens_before, visual_features.shape[-1]), decision


def _prune_flat_token_scores(
    visual_features: torch.Tensor,
    patch_scores: torch.Tensor,
    question: str,
    tokenizer,
    language_model,
    config: VisualPruningConfig,
) -> Tuple[torch.Tensor, VisualPruningDecision]:
    num_patches, tokens_per_patch, _ = visual_features.shape
    tokens_before = int(num_patches * tokens_per_patch)

    extractor = QuestionCueExtractor()
    normalized_question = extractor.normalize_question(question)
    direction_prior, direction_confidence, referenced_views = extractor.infer_direction_prior(normalized_question)

    flat_scores = patch_scores.reshape(-1)
    patch_probs = torch.softmax(flat_scores / config.relevance_temp, dim=0)
    entropy_norm = _shannon_entropy(patch_probs) / math.log(max(2, patch_probs.numel()))
    concentration = _normalized_hhi(patch_probs)
    complexity_proxy = torch.stack([entropy_norm, 1.0 - concentration]).mean().clamp(0.0, 1.0)

    keep_ratio = _resolve_keep_ratio(config.mode, config, complexity_proxy)
    if config.target_tokens_after and config.target_tokens_after > 0:
        keep_ratio = float(config.target_tokens_after / max(1, tokens_before))
    keep_counts: List[int] = []
    pruned_patches: List[torch.Tensor] = []
    for patch_idx in range(num_patches):
        keep_count = max(int(config.min_tokens_per_patch), round(keep_ratio * tokens_per_patch))
        keep_count = max(1, min(int(tokens_per_patch), keep_count))
        keep_counts.append(keep_count)
        top_indices = torch.topk(patch_scores[patch_idx], k=keep_count).indices.sort().values
        pruned_patches.append(visual_features[patch_idx].index_select(0, top_indices))

    pruned = torch.cat(pruned_patches, dim=0)
    tokens_after = int(pruned.shape[0])
    decision = VisualPruningDecision(
        mode=config.mode,
        total_keep_ratio=float(tokens_after / tokens_before),
        total_keep_count=tokens_after,
        tokens_before=tokens_before,
        tokens_after=tokens_after,
        per_patch_keep_counts=keep_counts,
        per_patch_keep_ratios=[count / tokens_per_patch for count in keep_counts],
        complexity_proxy=float(complexity_proxy),
        patch_entropy=float(entropy_norm),
        patch_concentration=float(concentration),
        direction_prior=direction_prior,
        direction_confidence=direction_confidence,
        referenced_views=referenced_views,
        selector_mode="topk",
    )
    return pruned, decision


def _prune_p2d_mainline_sixview(
    visual_features: torch.Tensor,
    question: str,
    tokenizer,
    language_model,
    config: VisualPruningConfig,
) -> Tuple[torch.Tensor, VisualPruningDecision]:
    num_patches, tokens_per_patch, hidden_size = visual_features.shape
    tokens_before = int(num_patches * tokens_per_patch)
    flat_features = visual_features.reshape(tokens_before, hidden_size)
    device = flat_features.device

    extractor = QuestionCueExtractor()
    normalized_question = extractor.normalize_question(question)
    direction_prior, direction_confidence, referenced_views = extractor.infer_direction_prior(normalized_question)
    token_view_ids = _build_stitched_token_view_ids(num_patches, tokens_per_patch, config, device)

    view_tokens: List[torch.Tensor] = []
    view_global_indices: List[torch.Tensor] = []
    for view_idx in range(len(VIEW_NAMES)):
        indices = torch.where(token_view_ids == view_idx)[0]
        view_global_indices.append(indices)
        view_tokens.append(flat_features.index_select(0, indices))

    norm_view_tokens = [F.normalize(tokens.float(), dim=1) for tokens in view_tokens]
    pooled_views = [F.normalize(tokens.float().mean(dim=0), dim=0) for tokens in view_tokens]
    global_visual_summary = F.normalize(torch.stack(pooled_views, dim=0).mean(dim=0), dim=0)

    anchor_specs = _build_anchor_specs(normalized_question, referenced_views)
    combined_view_scores = torch.zeros(len(VIEW_NAMES), device=device)
    combined_patch_scores = [torch.zeros(tokens.shape[0], device=device) for tokens in view_tokens]
    patch_focus_scores = torch.zeros(len(VIEW_NAMES), device=device)

    for text, weight in anchor_specs:
        anchor = _visual_soft_text_anchor(text, tokenizer, language_model, device, global_visual_summary)
        pooled_similarity = torch.stack([(anchor * pooled).sum() for pooled in pooled_views])
        combined_view_scores += weight * pooled_similarity
        for view_idx, norm_tokens in enumerate(norm_view_tokens):
            patch_scores = norm_tokens @ anchor
            combined_patch_scores[view_idx] += weight * patch_scores
            patch_focus_scores[view_idx] += weight * _patch_focus_summary(patch_scores)

    combined_view_scores = _mean_tensors(combined_view_scores, patch_focus_scores)

    direction_prior_tensor = torch.tensor(
        [float(direction_prior[name]) for name in VIEW_NAMES],
        device=device,
        dtype=combined_view_scores.dtype,
    )
    direction_log_bias = torch.log(direction_prior_tensor.clamp_min(1e-4))
    direction_log_bias = direction_log_bias - direction_log_bias.mean()
    direction_gate = max(0.0, min(1.0, float(direction_confidence)))
    combined_view_scores = combined_view_scores + direction_gate * direction_log_bias

    view_temp = max(float(config.view_relevance_temp or config.relevance_temp), 1e-6)
    view_probs = torch.softmax(combined_view_scores / view_temp, dim=0)
    view_entropy_norm = _shannon_entropy(view_probs) / math.log(len(VIEW_NAMES))
    view_concentration_norm = _normalized_hhi(view_probs)
    visual_dispersion = _compute_visual_dispersion(norm_view_tokens, pooled_views)
    cross_view_redundancy = _compute_cross_view_redundancy(pooled_views)

    weighted_patch_entropy = torch.zeros((), device=device, dtype=view_probs.dtype)
    weighted_patch_concentration = torch.zeros((), device=device, dtype=view_probs.dtype)
    patch_focus_values = torch.zeros(len(VIEW_NAMES), device=device, dtype=view_probs.dtype)
    for view_idx, (view_prob, patch_scores) in enumerate(zip(view_probs, combined_patch_scores)):
        patch_probs = torch.softmax(patch_scores / config.relevance_temp, dim=0)
        weighted_patch_entropy = weighted_patch_entropy + view_prob * (_shannon_entropy(patch_probs) / math.log(patch_probs.numel()))
        weighted_patch_concentration = weighted_patch_concentration + view_prob * _normalized_hhi(patch_probs)
        patch_focus_values[view_idx] = _patch_focus_summary(patch_scores)

    view_spread_score = _mean_tensors(view_entropy_norm, 1.0 - view_concentration_norm)
    patch_spread_score = _mean_tensors(weighted_patch_entropy, 1.0 - weighted_patch_concentration)
    visual_complexity = _mean_tensors(view_spread_score, patch_spread_score, visual_dispersion).clamp(0.0, 1.0)
    keep_ratio = _resolve_keep_ratio(config.mode, config, visual_complexity)

    focus_weights = torch.softmax(patch_focus_values / view_temp, dim=0)
    visual_alloc_weights = _mean_tensors(view_probs, focus_weights)
    direction_weight = max(0.0, min(1.0, config.direction_prior_weight)) * direction_gate
    alloc_weights = (1.0 - direction_weight) * visual_alloc_weights + direction_weight * direction_prior_tensor
    alloc_weights = alloc_weights / alloc_weights.sum().clamp_min(1e-6)

    total_keep_count = _resolve_total_keep_count(
        config.mode,
        config,
        visual_complexity,
        tokens_before,
        len(VIEW_NAMES),
    )
    view_token_counts = [int(indices.numel()) for indices in view_global_indices]
    average_tokens_per_view = tokens_before / len(VIEW_NAMES)
    floor_count = max(1, round((config.min_keep_ratio * average_tokens_per_view) / len(VIEW_NAMES)))
    view_keep_counts, view_floor_counts, view_alloc_weights = _allocate_counts_with_absolute_floor(
        total_keep_count,
        alloc_weights,
        view_token_counts,
        floor_count,
    )

    selected_global_indices: List[torch.Tensor] = []
    for view_idx, keep_count in enumerate(view_keep_counts):
        local_indices = _select_farway(
            view_tokens[view_idx],
            combined_patch_scores[view_idx],
            keep_count,
            config,
        )
        selected_global_indices.append(view_global_indices[view_idx].index_select(0, local_indices))

    selected = torch.cat(selected_global_indices).sort().values
    pruned = flat_features.index_select(0, selected)
    tokens_after = int(pruned.shape[0])

    patch_ids = torch.div(selected, tokens_per_patch, rounding_mode="floor")
    per_patch_keep_counts = [
        int((patch_ids == patch_idx).sum().item())
        for patch_idx in range(num_patches)
    ]
    decision = VisualPruningDecision(
        mode=config.mode,
        total_keep_ratio=float(tokens_after / tokens_before),
        total_keep_count=tokens_after,
        tokens_before=tokens_before,
        tokens_after=tokens_after,
        per_patch_keep_counts=per_patch_keep_counts,
        per_patch_keep_ratios=[count / tokens_per_patch for count in per_patch_keep_counts],
        complexity_proxy=float(visual_complexity),
        patch_entropy=float(weighted_patch_entropy),
        patch_concentration=float(weighted_patch_concentration),
        direction_prior=direction_prior,
        direction_confidence=direction_confidence,
        referenced_views=referenced_views,
        view_keep_counts=view_keep_counts,
        view_keep_ratios=[
            count / max(1, total)
            for count, total in zip(view_keep_counts, view_token_counts)
        ],
        view_token_counts=view_token_counts,
        view_probs=[float(x) for x in view_probs],
        view_alloc_weights=view_alloc_weights,
        view_floor_counts=view_floor_counts,
        view_spread_score=float(view_spread_score),
        patch_spread_score=float(patch_spread_score),
        visual_dispersion=float(visual_dispersion),
        cross_view_redundancy=float(cross_view_redundancy),
        selector_mode=config.selector_mode,
    )
    return pruned, decision


@torch.no_grad()
def prune_visual_features(
    visual_features: torch.Tensor,
    question: str,
    tokenizer,
    language_model,
    config: VisualPruningConfig,
) -> Tuple[torch.Tensor, VisualPruningDecision]:
    if visual_features.ndim != 3:
        raise ValueError(f"visual_features must be [num_patches, tokens, hidden], got {tuple(visual_features.shape)}")
    if config.mode == "full":
        return _decision_for_full(visual_features)

    if config.mode == "p2d_mainline_sixview":
        return _prune_p2d_mainline_sixview(visual_features, question, tokenizer, language_model, config)

    anchor = _text_anchor(question, tokenizer, language_model, visual_features.device)
    norm_tokens = F.normalize(visual_features.float(), dim=-1)
    patch_scores = torch.matmul(norm_tokens, anchor)
    return _prune_flat_token_scores(visual_features, patch_scores, question, tokenizer, language_model, config)
