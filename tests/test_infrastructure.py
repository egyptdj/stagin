"""Validation tests for the testing infrastructure setup."""

import pytest
import numpy as np
import pandas as pd
from pathlib import Path


def test_pytest_works():
    """Basic test to verify pytest is working."""
    assert True


def test_numpy_import():
    """Test numpy import and basic functionality."""
    arr = np.array([1, 2, 3, 4, 5])
    assert arr.sum() == 15


def test_pandas_import():
    """Test pandas import and basic functionality."""
    df = pd.DataFrame({'a': [1, 2, 3], 'b': [4, 5, 6]})
    assert len(df) == 3
    assert list(df.columns) == ['a', 'b']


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
    df = pd.read_csv(sample_csv_file)
    assert len(df) == 5
    assert list(df.columns) == ['id', 'value', 'category']


def test_sample_numpy_array_fixture(sample_numpy_array):
    """Test the sample numpy array fixture."""
    assert isinstance(sample_numpy_array, np.ndarray)
    assert sample_numpy_array.shape == (10, 10)
    assert 0 <= sample_numpy_array.min() <= 1
    assert 0 <= sample_numpy_array.max() <= 1


def test_sample_brain_data_fixture(sample_brain_data):
    """Test the sample brain data fixture."""
    assert isinstance(sample_brain_data, dict)
    assert 'shape' in sample_brain_data
    assert 'affine' in sample_brain_data
    assert 'data' in sample_brain_data
    assert sample_brain_data['shape'] == (91, 109, 91)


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
    time.sleep(0.1)  # Simulate slow operation
    assert True


def test_environment_variables(environment_variables):
    """Test environment variables fixture."""
    import os
    assert os.getenv('TEST_MODE') == 'true'
    assert os.getenv('LOG_LEVEL') == 'DEBUG'


def test_random_seed_fixture(sample_numpy_array):
    """Test that random seed is set for reproducible results."""
    arr1 = np.random.rand(5)
    np.random.seed(42)  # Reset seed
    arr2 = np.random.rand(5)
    # Arrays should be different since fixture resets seed before each test
    assert not np.array_equal(arr1, arr2)


def test_logging_capture(capture_logs):
    """Test log capturing functionality."""
    import logging
    logger = logging.getLogger(__name__)
    logger.info("Test log message")
    
    assert len(capture_logs.records) == 1
    assert capture_logs.records[0].message == "Test log message"
    assert "Test log message" in capture_logs.text