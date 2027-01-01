"""Stage 2 freezing, optimizer groups and teacher updates."""

import torch


def stage2_parameter_groups(model, config, *, initialize_target=True):
    """Freeze the model and return trainable groups in the original AdamW order."""
    encoder = model.generator.shared_encoder
    predictor = model.soh_predictor
    for param in model.parameters():
        param.requires_grad = False

    if initialize_target:
        with torch.no_grad():
            encoder.encoder_head_target.load_state_dict(encoder.encoder_head_source.state_dict())

    special = [
        encoder.global_query_source,
        *encoder.condition_feature.seq_ln_st["target"].parameters(),
        *encoder.global_ln_tgt.parameters(),
        *encoder.encoder_head_target.parameters(),
        *model.domain_mapper.parameters(),
    ]
    if hasattr(encoder, "mix_gate_tgt"):
        special.append(encoder.mix_gate_tgt)

    groups = [
        {
            "params": [
                encoder.global_query_target,
                predictor.cond_gate_alpha["target"],
                predictor.output_scale["target"],
                predictor.output_bias["target"],
            ],
            "lr": config.get("lr_target_critical", 1e-3),
            "name": "target_critical",
        },
        {
            "params": [predictor.tgt_gate, *predictor.fz_last_tgt.parameters()],
            "lr": config.get("lr_soh_head", 1e-3),
            "name": "target_critical_head",
        },
        {
            "params": special,
            "lr": config.get("lr_target_special", 5e-5),
            "name": "target_special",
        },
        {
            "params": [
                *model.domain_disc.parameters(),
                *model.cond_domain_disc.parameters(),
            ],
            "lr": config.get("lr_discriminator", 1e-5),
            "name": "discriminators",
        },
        {
            "params": list(encoder.encoder_head_source.parameters()),
            "lr": config.get("lr_attn_src", 5e-5),
            "name": "encoder_src",
        },
        {
            "params": [
                *encoder.cross_attention_layers[-1].parameters(),
                *encoder.self_attention_layers[-1].parameters(),
            ],
            "lr": config.get("lr_attn", 1e-5),
            "name": "attn_lowlr",
        },
    ]
    for group in groups:
        for param in group["params"]:
            param.requires_grad = True

    # These norms participate in gradient clipping but have no AdamW updates.
    for param in encoder.layer_norms.parameters():
        param.requires_grad = True
    return [group for group in groups if group["params"]]


@torch.no_grad()
def update_teacher(teacher, model, momentum=0.995):
    """Average parameters and floating-point buffers. Copy all other buffers."""
    for ema, student in zip(teacher.parameters(), model.parameters()):
        if torch.isfinite(student).all() and torch.isfinite(ema).all():
            ema.mul_(momentum).add_(student, alpha=1 - momentum)

    for ema, student in zip(teacher.buffers(), model.buffers()):
        if torch.is_floating_point(ema):
            ema.mul_(momentum).add_(student, alpha=1 - momentum)
        else:
            ema.copy_(student)
