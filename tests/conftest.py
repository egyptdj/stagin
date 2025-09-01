"""Shared pytest fixtures for the test suite."""

import pytest
import tempfile
import shutil
import os
from pathlib import Path
from unittest.mock import Mock, MagicMock


@pytest.fixture
def temp_dir():
    """Create a temporary directory for test files."""
    temp_path = tempfile.mkdtemp()
    yield Path(temp_path)
    shutil.rmtree(temp_path)


@pytest.fixture
def sample_csv_file(temp_dir):
    """Create a sample CSV file for testing."""
    csv_path = temp_dir / "sample.csv"
    csv_content = "id,value,category\n1,10.1,A\n2,20.2,B\n3,30.3,A\n4,40.4,C\n5,50.5,B\n"
    csv_path.write_text(csv_content)
    return csv_path


@pytest.fixture
def sample_numpy_array():
    """Create a sample numpy array for testing."""
    try:
        import numpy as np
        return np.random.rand(10, 10)
    except ImportError:
        return [[0.5 for _ in range(10)] for _ in range(10)]


@pytest.fixture
def sample_brain_data():
    """Create sample brain imaging data structure."""
    try:
        import numpy as np
        return {
            'shape': (91, 109, 91),
            'affine': np.eye(4),
            'header': {'dim': [4, 91, 109, 91, 1, 1, 1, 1]},
            'data': np.random.rand(91, 109, 91)
        }
    except ImportError:
        return {
            'shape': (91, 109, 91),
            'affine': [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]],
            'header': {'dim': [4, 91, 109, 91, 1, 1, 1, 1]},
            'data': [[[0.5 for _ in range(91)] for _ in range(109)] for _ in range(91)]
        }


@pytest.fixture
def mock_logger():
    """Mock logger for testing."""
    return Mock()


@pytest.fixture
def mock_telegram_bot():
    """Mock Telegram bot for testing."""
    bot = MagicMock()
    bot.send_message.return_value = Mock(message_id=123)
    return bot


@pytest.fixture
def sample_config():
    """Sample configuration dictionary."""
    return {
        'data_path': '/path/to/data',
        'output_path': '/path/to/output',
        'batch_size': 32,
        'learning_rate': 0.001,
        'epochs': 100,
        'device': 'cpu'
    }


@pytest.fixture
def mock_torch_model():
    """Mock PyTorch model for testing."""
    model = MagicMock()
    model.eval.return_value = model
    model.train.return_value = model
    model.forward.return_value = Mock()
    return model


@pytest.fixture
def sample_dataloader():
    """Sample data loader mock."""
    dataloader = MagicMock()
    dataloader.__iter__.return_value = iter([
        (np.random.rand(32, 3, 64, 64), np.random.randint(0, 2, (32,)))
        for _ in range(10)
    ])
    dataloader.__len__.return_value = 10
    return dataloader


@pytest.fixture
def mock_matplotlib():
    """Mock matplotlib for testing plots."""
    import matplotlib.pyplot as plt
    with pytest.MonkeyPatch().context() as m:
        mock_plt = MagicMock()
        m.setattr(plt, 'figure', mock_plt.figure)
        m.setattr(plt, 'show', mock_plt.show)
        m.setattr(plt, 'savefig', mock_plt.savefig)
        yield mock_plt


@pytest.fixture
def environment_variables():
    """Fixture to manage environment variables during tests."""
    original_environ = os.environ.copy()
    test_environ = {
        'TEST_MODE': 'true',
        'DATA_PATH': '/tmp/test_data',
        'LOG_LEVEL': 'DEBUG'
    }
    os.environ.update(test_environ)
    yield test_environ
    os.environ.clear()
    os.environ.update(original_environ)


@pytest.fixture(autouse=True)
def reset_random_seed():
    """Reset random seeds for reproducible tests."""
    import random
    random.seed(42)
    try:
        import numpy as np
        np.random.seed(42)
    except ImportError:
        pass
    try:
        import torch
        torch.manual_seed(42)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(42)
            torch.cuda.manual_seed_all(42)
    except ImportError:
        pass


@pytest.fixture
def capture_logs(caplog):
    """Enhanced log capturing fixture."""
    import logging
    caplog.set_level(logging.DEBUG)
    return caplog