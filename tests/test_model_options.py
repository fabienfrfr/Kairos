import pytest
import torch

from kairos.modeling import KairosConfig, KairosDiffusionFM

FIXES = {"codec_mixer_residual": True, "absolute_positions": True, "tie_word_embeddings": False}


def build(**options):
    torch.manual_seed(0)
    config = KairosConfig(vocab_size=64, d_model=32, n_layers=1, n_heads=4, num_scales=2, stride=3, **options)
    return KairosDiffusionFM(config).eval()


def test_defaults_keep_the_tied_head_and_no_position_table():
    model = build()
    assert model.lm_head.token_head.weight is model.embedding.token_embed.weight
    assert model.positions is None


def test_fixes_keep_existing_parameter_names_and_run():
    base, fixed = build(), build(**FIXES)
    assert set(base.state_dict()) <= set(fixed.state_dict())
    assert fixed.lm_head.token_head.weight is not fixed.embedding.token_embed.weight
    assert fixed.positions.weight.std() > 0.5
    with torch.no_grad():
        assert fixed(input_ids=torch.randint(0, 64, (2, 18))).logits.shape == (2, 18, 64)


def test_positions_beyond_the_table_are_refused():
    model = build(absolute_positions=True)
    with pytest.raises(ValueError, match="max_position_embeddings"):
        model(input_ids=torch.zeros((1, model.config.max_position_embeddings + 9), dtype=torch.long))


def test_fix_options_survive_a_config_and_state_dict_reload():
    model = build(**FIXES)
    again = KairosDiffusionFM(KairosConfig(**model.config.to_dict())).eval()
    again.load_state_dict(model.state_dict())
    ids = torch.randint(0, 64, (1, 18))
    with torch.no_grad():
        torch.testing.assert_close(again(input_ids=ids).logits, model(input_ids=ids).logits)


def test_ablation_settings_split_the_fixes():
    rescaled = build(embedding_unit_rms=True)
    assert rescaled.positions is None and rescaled.config.embedding_unit_rms
    assert build(absolute_positions=True).config.embedding_unit_rms
    plain = build(tie_word_embeddings=False, untied_head_wide_init=False).lm_head.token_head
    assert plain.bias is None and plain.weight.std() < 0.03
