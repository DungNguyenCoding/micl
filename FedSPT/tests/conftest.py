from pathlib import Path
import pytest
import torch
from fedspt.config import load_config

@pytest.fixture(autouse=True)
def cpu_threads():
    torch.set_num_threads(1)

@pytest.fixture
def tiny_config():
    return load_config(Path(__file__).resolve().parents[1]/'scripts/configs/base/synthetic_test.yaml')
