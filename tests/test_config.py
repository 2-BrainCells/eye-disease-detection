"""Unit tests for configuration loading — no GPU required."""

from eye_vlm import config


def test_classes_count():
    assert config.NUM_CLASSES == 9
    assert len(config.CLASSES) == 9


def test_class_mappings_consistent():
    for i, cls in enumerate(config.CLASSES):
        assert config.CLASS_TO_ID[cls] == i
        assert config.ID_TO_CLASS[i] == cls


def test_captions_cover_all_classes():
    for cls in config.CLASSES:
        assert cls in config.CAPTIONS, f"Missing caption for: {cls}"
        cap = config.CAPTIONS[cls]
        for field in ("findings", "affected_regions", "disease_features", "key_observations"):
            assert field in cap and len(cap[field]) > 10, f"Empty caption field '{field}' for {cls}"


def test_config_values_have_expected_types():
    assert isinstance(config.vit_training["learning_rate"], float)
    assert isinstance(config.vit_training["num_epochs"], int)
    assert isinstance(config.vlm_training["lora_dropout"], float)
    assert 0 < config.vlm_training["lora_dropout"] < 1


def test_model_ids_are_nonempty_strings():
    assert config.models["vit_base_id"].startswith("microsoft/")
    assert config.models["vlm_base_id"].startswith("Qwen/")


def test_inference_config_sensible_defaults():
    assert 1 <= config.inference["top_k_priors"] <= config.NUM_CLASSES
    assert 0 <= config.inference["vlm_temperature"] <= 1.0
    assert config.inference["vlm_max_new_tokens"] > 50
