from eca.config import ExpConfig

def test_default_dimensions_match_spec():
    c = ExpConfig()
    assert (c.W, c.H, c.C) == (24, 20, 6)
    assert c.T == 480
    assert c.rollout_tokens == 336
    assert c.context_tokens == 144
    assert c.device == "cpu"

def test_code_bits_fsq_and_binary():
    assert ExpConfig(quantizer="fsq", fsq_levels=(4,) * 8).code_bits == 16.0
    assert ExpConfig(quantizer="binary", n_code_dims=8).code_bits == 8.0
    assert ExpConfig(quantizer="none").code_bits == 0.0

def test_split_seed_and_train_class_subset_default_to_unchanged_behaviour():
    c = ExpConfig()
    assert c.split_seed == 0
    assert c.train_class_subset == 0

def test_code_entropy_bonus_defaults_to_disabled():
    """New knob added for the collapse diagnosis. Must default to 0.0 so
    every existing result (and every existing test) stays reproducible."""
    assert ExpConfig().code_entropy_bonus == 0.0

def test_encoder_pool_defaults_to_mean():
    """New knob added for the collapse diagnosis (hypothesis 4). Must
    default to 'mean' so every existing result stays reproducible."""
    assert ExpConfig().encoder_pool == "mean"
