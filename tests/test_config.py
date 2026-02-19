from transpai.config import Config


def test_config_from_dict_defaults():
    config = Config.from_dict({"shot_number": 123456})
    assert config.shot_number == 123456
    assert config.base_path == "/p/transparch/result/NSTX"
    assert config.time_index == 0
    assert config.verbosity == 1


def test_config_overrides():
    config = Config.from_dict({"shot_number": 123456})
    updated = config.with_overrides(shot_number=654321, run_id="H56", time_index=3, verbosity=2)
    assert updated.shot_number == 654321
    assert updated.run_id == "H56"
    assert updated.time_index == 3
    assert updated.verbosity == 2


def test_config_xpoint_lcfs_methods():
    config = Config.from_dict({"shot_number": 123456})
    assert config.xpoint_method == "legacy"
    assert config.lcfs_method == "legacy"
    updated = config.with_overrides(xpoint_method="subgrid_quadratic", lcfs_method="levelset_projected")
    assert updated.xpoint_method == "subgrid_quadratic"
    assert updated.lcfs_method == "levelset_projected"
