import numpy as np
import pytest
import torch
from PIL import Image

from jetbot_nav.data import eval_transform
from jetbot_nav.model import (
    ARCHITECTURES,
    build_model,
    image_to_tensor,
    load_checkpoint,
    predict_probabilities,
    save_checkpoint,
)
from jetbot_nav.policy import CLASS_NAMES


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    return build_model()


def random_image(seed=0):
    return np.random.default_rng(seed).integers(0, 256, (224, 224, 3), dtype=np.uint8)


def test_output_has_one_score_per_class(model):
    assert model(torch.zeros(2, 3, 224, 224)).shape == (2, len(CLASS_NAMES))


@pytest.mark.parametrize("arch", ARCHITECTURES)
def test_every_network_has_three_outputs_and_survives_saving(arch, tmp_path):
    if arch == "dinov2_small":
        pytest.importorskip("timm")
    torch.manual_seed(0)
    network = build_model(arch=arch)
    path = str(tmp_path / "model.pth")
    save_checkpoint(path, network)
    loaded, _ = load_checkpoint(path)
    batch = image_to_tensor(random_image())
    assert loaded.arch == arch
    assert len(predict_probabilities(loaded, batch)[0]) == len(CLASS_NAMES)
    assert predict_probabilities(loaded, batch) == predict_probabilities(network, batch)


def test_only_the_last_layer_of_dinov2_is_trained():
    pytest.importorskip("timm")
    network = build_model(arch="dinov2_small")
    trained = [n for n, p in network.named_parameters() if p.requires_grad]
    assert trained == ["head.weight", "head.bias"]


def test_unknown_network_is_rejected():
    with pytest.raises(ValueError, match="unknown architecture"):
        build_model(arch="resnet")


def test_dropout_can_be_left_on_for_the_comparison_with_2022(model):
    batch = image_to_tensor(random_image())
    results = [predict_probabilities(model, batch, dropout=True) for _ in range(3)]
    assert results[0] != results[1] or results[1] != results[2]
    assert predict_probabilities(model, batch) == predict_probabilities(model, batch)


def test_only_the_last_layer_differs_from_alexnet(model):
    layers = [m for m in model.classifier if isinstance(m, torch.nn.Linear)]
    assert [layer.out_features for layer in layers] == [4096, 4096, 3]


def test_repeated_predictions_are_identical(model):
    batch = image_to_tensor(random_image())
    model.train()  # start from the wrong mode on purpose: predicting must turn dropout off
    first = predict_probabilities(model, batch)
    assert all(predict_probabilities(model, batch) == first for _ in range(4))
    assert not model.training


def test_dropout_would_change_predictions(model):
    """Shows the 2022 bug: without eval(), the same image gives different scores."""
    batch = image_to_tensor(random_image())
    model.train()
    with torch.no_grad():
        assert not torch.equal(model(batch), model(batch))


def test_live_and_training_preprocessing_match():
    image = random_image(1)
    expected = eval_transform()(Image.fromarray(image)).unsqueeze(0)
    assert torch.allclose(image_to_tensor(image), expected, atol=1e-6)


def test_wrong_image_shape_is_rejected():
    with pytest.raises(ValueError, match="224x224"):
        image_to_tensor(np.zeros((100, 100, 3), dtype=np.uint8))


def test_checkpoint_keeps_class_names_and_weights(model, tmp_path):
    path = str(tmp_path / "model.pth")
    save_checkpoint(path, model, info={"epoch": 3})
    loaded, info = load_checkpoint(path)
    assert info == {"epoch": 3}
    batch = image_to_tensor(random_image())
    assert predict_probabilities(loaded, batch) == predict_probabilities(model, batch)


def test_jetson_checkpoint_uses_the_old_file_format(model, tmp_path):
    path = tmp_path / "jetson.pth"
    save_checkpoint(str(path), model, for_jetson=True)
    assert path.read_bytes()[:2] != b"PK"  # new PyTorch files are zip archives
    saved = torch.load(path, weights_only=False)  # safe here: the test just wrote this file
    assert saved["class_names"] == list(CLASS_NAMES)
    assert torch.equal(saved["state_dict"]["features.0.bias"], model.features[0].bias)


def test_changed_class_order_is_rejected(model, tmp_path):
    path = str(tmp_path / "model.pth")
    save_checkpoint(path, model, class_names=["free", "blocked", "stop"])
    with pytest.raises(ValueError, match="class order"):
        load_checkpoint(path)


def test_plain_2022_state_dict_is_rejected(model, tmp_path):
    path = str(tmp_path / "old.pth")
    torch.save(model.state_dict(), path)
    with pytest.raises(ValueError, match="no class names"):
        load_checkpoint(path)
