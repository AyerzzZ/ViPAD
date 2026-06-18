from .ViPAD import ViPAD


def build_model(name: str, state_dict: dict, design_details=None):
    """根据 CLIP 权重结构构建 ViPAD 模型。"""
    vit = "visual.proj" in state_dict

    if vit:
        vision_width = state_dict["visual.conv1.weight"].shape[0]
        vision_layers = len([
            key for key in state_dict.keys()
            if key.startswith("visual.") and key.endswith(".attn.in_proj_weight")
        ])
        vision_patch_size = state_dict["visual.conv1.weight"].shape[-1]
        grid_size = round((state_dict["visual.positional_embedding"].shape[0] - 1) ** 0.5)
        image_resolution = vision_patch_size * grid_size
    else:
        counts = [
            len(set(key.split(".")[2] for key in state_dict if key.startswith(f"visual.layer{block}")))
            for block in [1, 2, 3, 4]
        ]
        vision_layers = tuple(counts)
        vision_width = state_dict["visual.layer1.0.conv1.weight"].shape[0]
        output_width = round((state_dict["visual.attnpool.positional_embedding"].shape[0] - 1) ** 0.5)
        vision_patch_size = None
        assert output_width ** 2 + 1 == state_dict["visual.attnpool.positional_embedding"].shape[0]
        image_resolution = output_width * 32

    embed_dim = state_dict["text_projection"].shape[1]
    context_length = state_dict["positional_embedding"].shape[0]
    vocab_size = state_dict["token_embedding.weight"].shape[0]
    transformer_width = state_dict["ln_final.weight"].shape[0]
    transformer_heads = transformer_width // 64
    transformer_layers = len(set(
        key.split(".")[2] for key in state_dict if key.startswith("transformer.resblocks")
    ))

    model = ViPAD(
        embed_dim,
        image_resolution, vision_layers, vision_width, vision_patch_size,
        context_length, vocab_size, transformer_width, transformer_heads, transformer_layers,
    )

    for key in ["visual.anomaly_token", "visual.normal_token"]:
        if key in state_dict:
            del state_dict[key]

    if "visual.positional_embedding" in state_dict:
        loaded_pos_embed = state_dict["visual.positional_embedding"]
        state_dict["visual.positional_embedding_frozen"] = loaded_pos_embed

        class_token_pos = loaded_pos_embed[0:1, :]
        state_dict["visual.anomaly_pos"] = class_token_pos
        state_dict["visual.normal_pos"] = class_token_pos.clone()

        del state_dict["visual.positional_embedding"]

    for key in ["input_resolution", "context_length", "vocab_size"]:
        if key in state_dict:
            del state_dict[key]

    model.load_state_dict(state_dict, strict=False)
    return model.eval()
