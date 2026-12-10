from finsight import config


def test_data_folders_exist():
    assert config.RAW_DIR.is_dir()
    assert config.PROCESSED_DIR.is_dir()


def test_paths_are_inside_project():
    assert config.RAW_DIR.is_relative_to(config.PROJECT_ROOT)
