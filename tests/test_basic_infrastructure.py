"""Basic validation tests for the testing infrastructure setup."""

import pytest
import os
from pathlib import Path


def test_pytest_works():
    """Basic test to verify pytest is working."""
    assert True


def test_python_version():
    """Test Python version compatibility."""
    import sys
    assert sys.version_info >= (3, 8)


def test_pathlib_functionality():
    """Test pathlib basic functionality."""
    test_path = Path("/tmp/test")
    assert isinstance(test_path, Path)
    assert test_path.name == "test"


def test_temp_dir_fixture(temp_dir):
    """Test the temporary directory fixture."""
    assert temp_dir.exists()
    assert temp_dir.is_dir()
    
    test_file = temp_dir / "test.txt"
    test_file.write_text("Hello, World!")
    assert test_file.exists()
    assert test_file.read_text() == "Hello, World!"


def test_sample_csv_fixture(sample_csv_file):
    """Test the sample CSV file fixture."""
    assert sample_csv_file.exists()
    content = sample_csv_file.read_text()
    lines = content.strip().split('\n')
    assert len(lines) == 6  # header + 5 data rows
    assert lines[0] == "id,value,category"


def test_mock_logger_fixture(mock_logger):
    """Test the mock logger fixture."""
    mock_logger.info("Test message")
    mock_logger.info.assert_called_once_with("Test message")


def test_sample_config_fixture(sample_config):
    """Test the sample configuration fixture."""
    assert isinstance(sample_config, dict)
    assert 'batch_size' in sample_config
    assert sample_config['batch_size'] == 32


@pytest.mark.unit
def test_unit_marker():
    """Test that unit marker works."""
    assert True


@pytest.mark.integration
def test_integration_marker():
    """Test that integration marker works."""
    assert True


@pytest.mark.slow
def test_slow_marker():
    """Test that slow marker works."""
    import time
    time.sleep(0.05)  # Simulate slow operation (reduced from 0.1s)
    assert True


def test_environment_variables(environment_variables):
    """Test environment variables fixture."""
    assert os.getenv('TEST_MODE') == 'true'
    assert os.getenv('LOG_LEVEL') == 'DEBUG'


def test_logging_capture(capture_logs):
    """Test log capturing functionality."""
    import logging
    logger = logging.getLogger(__name__)
    logger.info("Test log message")
    
    assert len(capture_logs.records) == 1
    assert capture_logs.records[0].message == "Test log message"
    assert "Test log message" in capture_logs.text


def test_project_structure():
    """Test that project structure is in place."""
    project_root = Path("/workspace")
    assert (project_root / "tests").exists()
    assert (project_root / "tests" / "__init__.py").exists()
    assert (project_root / "tests" / "unit").exists()
    assert (project_root / "tests" / "integration").exists()
    assert (project_root / "tests" / "conftest.py").exists()
    assert (project_root / "pyproject.toml").exists()


def test_pyproject_toml_structure():
    """Test that pyproject.toml has correct structure."""
    import tomllib
    
    project_root = Path("/workspace")
    pyproject_path = project_root / "pyproject.toml"
    
    with open(pyproject_path, "rb") as f:
        config = tomllib.load(f)
    
    assert "tool" in config
    assert "poetry" in config["tool"]
    assert "pytest" in config["tool"]
    assert "coverage" in config["tool"]
    
    # Check poetry configuration
    poetry_config = config["tool"]["poetry"]
    assert "dependencies" in poetry_config
    assert "group" in poetry_config
    assert "test" in poetry_config["group"]
    
    # Check pytest configuration
    pytest_config = config["tool"]["pytest"]["ini_options"]
    assert "testpaths" in pytest_config
    assert pytest_config["testpaths"] == ["tests"]