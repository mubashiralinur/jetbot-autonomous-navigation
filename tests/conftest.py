"""Small images generated at test time. Their scores are never reported as results."""

import pytest
import torch

from jetbot_nav.demo_data import generate


@pytest.fixture(autouse=True)
def few_threads():
    torch.set_num_threads(2)


@pytest.fixture(scope="session")
def tiny_dataset(tmp_path_factory):
    """Ten synthetic drawings per class."""
    root = tmp_path_factory.mktemp("tiny")
    generate(root, per_class=10, seed=1)
    return root
