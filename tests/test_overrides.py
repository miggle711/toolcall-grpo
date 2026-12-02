import pytest

from toolcall_grpo.train import apply_overrides


@pytest.mark.parametrize("section", ["grpo", "sft"])
def test_seed_and_max_steps_override_only_what_is_given(section):
    cfg = {section: {"seed": 0, "max_steps": 300, "learning_rate": 1e-4}}
    apply_overrides(cfg, section, seed=2)
    assert cfg[section] == {"seed": 2, "max_steps": 300, "learning_rate": 1e-4}
    apply_overrides(cfg, section, max_steps=20)
    assert cfg[section] == {"seed": 2, "max_steps": 20, "learning_rate": 1e-4}
    apply_overrides(cfg, section)  # nothing given, nothing changes
    assert cfg[section]["seed"] == 2 and cfg[section]["max_steps"] == 20
