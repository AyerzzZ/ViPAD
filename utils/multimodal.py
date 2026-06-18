"""
澶氭ā鎬佽緟鍔╁伐鍏凤細鏋勯€犳枃鏈師鍨嬨€佺敓鎴愭枃鏈紓甯稿浘锛屽苟瀹屾垚瑙嗚/鏂囨湰鍒嗘暟铻嶅悎銆?"""
import re
from functools import lru_cache

import numpy as np
import torch
import torch.nn.functional as F

from ViPAD_lib.simple_tokenizer import SimpleTokenizer


_TOKENIZER = SimpleTokenizer()


NORMAL_TEMPLATES = [
    "a photo of a normal {}.",
    "a close-up photo of an intact {}.",
    "a photo of a flawless {}.",
    "a photo of a good {}.",
]

ANOMALY_TEMPLATES = [
    "a photo of a defective {}.",
    "a close-up photo of a damaged {}.",
    "a photo of an anomalous {}.",
    "a photo of a broken {}.",
]


def clean_class_name(class_name):
    class_name = str(class_name).replace("_", " ")
    class_name = re.sub(r"(?<=\D)(\d+)$", r" \1", class_name)
    return class_name.strip()


def tokenize(texts, context_length=77, truncate=False):
    if isinstance(texts, str):
        texts = [texts]

    sot_token = _TOKENIZER.encoder["<|startoftext|>"]
    eot_token = _TOKENIZER.encoder["<|endoftext|>"]
    all_tokens = [[sot_token] + _TOKENIZER.encode(text) + [eot_token] for text in texts]
    result = torch.zeros(len(all_tokens), context_length, dtype=torch.long)

    for i, tokens in enumerate(all_tokens):
        if len(tokens) > context_length:
            if truncate:
                tokens = tokens[:context_length]
                tokens[-1] = eot_token
            else:
                raise RuntimeError(f"Input text is too long for context length {context_length}: {texts[i]}")
        result[i, :len(tokens)] = torch.tensor(tokens)
    return result


@lru_cache(maxsize=512)
def build_prompt_pair(class_name):
    class_name = clean_class_name(class_name)
    normal_prompts = tuple(template.format(class_name) for template in NORMAL_TEMPLATES)
    anomaly_prompts = tuple(template.format(class_name) for template in ANOMALY_TEMPLATES)
    return normal_prompts, anomaly_prompts


def encode_text_prototypes(model, class_names, device):
    normal_features = []
    anomaly_features = []

    with torch.no_grad():
        for class_name in class_names:
            normal_prompts, anomaly_prompts = build_prompt_pair(class_name)
            normal_tokens = tokenize(list(normal_prompts), model.context_length).to(device)
            anomaly_tokens = tokenize(list(anomaly_prompts), model.context_length).to(device)

            normal_proto = model.encode_text(normal_tokens)
            anomaly_proto = model.encode_text(anomaly_tokens)

            normal_proto = F.normalize(normal_proto, dim=-1, eps=1e-8).mean(dim=0)
            anomaly_proto = F.normalize(anomaly_proto, dim=-1, eps=1e-8).mean(dim=0)

            normal_features.append(F.normalize(normal_proto, dim=0, eps=1e-8))
            anomaly_features.append(F.normalize(anomaly_proto, dim=0, eps=1e-8))

    return torch.stack(normal_features, dim=0), torch.stack(anomaly_features, dim=0)


def generate_text_anomaly_map(text_anomaly_features, text_normal_features, patch_tokens, image_size):
    text_anomaly_features = F.normalize(text_anomaly_features, dim=1, eps=1e-8)
    text_normal_features = F.normalize(text_normal_features, dim=1, eps=1e-8)
    patch_tokens = F.normalize(patch_tokens, dim=2, eps=1e-8)

    anomaly_sim = torch.cosine_similarity(
        patch_tokens, text_anomaly_features.unsqueeze(1), dim=2
    )
    normal_sim = torch.cosine_similarity(
        patch_tokens, text_normal_features.unsqueeze(1), dim=2
    )
    anomaly_score = anomaly_sim - normal_sim

    bsz = anomaly_score.shape[0]
    patch_side = int(np.sqrt(anomaly_score.shape[1]))
    anomaly_map = anomaly_score.reshape(bsz, patch_side, patch_side)
    anomaly_map = F.interpolate(
        anomaly_map.unsqueeze(1),
        size=(image_size, image_size),
        mode="bilinear",
        align_corners=False,
    ).squeeze(1)
    return anomaly_map


def project_visual_features(model, visual_features):
    proj = getattr(getattr(model, "visual", None), "proj", None)
    if proj is None:
        return visual_features
    return visual_features @ proj


def visual_text_alignment_loss(visual_normal, visual_anomaly, text_normal, text_anomaly, margin=0.2):
    visual_normal = F.normalize(visual_normal, dim=1, eps=1e-8)
    visual_anomaly = F.normalize(visual_anomaly, dim=1, eps=1e-8)
    text_normal = F.normalize(text_normal.detach(), dim=1, eps=1e-8)
    text_anomaly = F.normalize(text_anomaly.detach(), dim=1, eps=1e-8)

    positive = (1 - F.cosine_similarity(visual_normal, text_normal, dim=1)).mean()
    positive = positive + (1 - F.cosine_similarity(visual_anomaly, text_anomaly, dim=1)).mean()

    negative_normal = F.relu(F.cosine_similarity(visual_normal, text_anomaly, dim=1) + margin).mean()
    negative_anomaly = F.relu(F.cosine_similarity(visual_anomaly, text_normal, dim=1) + margin).mean()
    return positive + 0.5 * (negative_normal + negative_anomaly)


def _map_confidence(anomaly_map, topk_ratio=0.05, eps=1e-6):
    score_map = torch.sigmoid(anomaly_map).flatten(1)
    k = max(1, int(score_map.shape[1] * topk_ratio))
    topk_mean = score_map.topk(k, dim=1).values.mean(dim=1)
    global_mean = score_map.mean(dim=1)
    return (topk_mean - global_mean).clamp_min(eps)


def fuse_visual_text_maps(visual_map, text_map, mode="dynamic", text_weight=0.35):
    if mode == "visual":
        weight = torch.zeros(visual_map.shape[0], device=visual_map.device, dtype=visual_map.dtype)
    elif mode == "text":
        weight = torch.ones(visual_map.shape[0], device=visual_map.device, dtype=visual_map.dtype)
    elif mode == "fixed":
        weight = torch.full((visual_map.shape[0],), text_weight, device=visual_map.device, dtype=visual_map.dtype)
    elif mode == "dynamic":
        visual_conf = _map_confidence(visual_map)
        text_conf = _map_confidence(text_map)
        weight = text_conf / (visual_conf + text_conf)
        weight = weight.clamp(0.15, 0.85)
    else:
        raise ValueError(f"Unsupported fusion mode: {mode}")

    weight_map = weight.view(-1, 1, 1)
    return (1 - weight_map) * visual_map + weight_map * text_map, weight

