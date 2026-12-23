import pytest
import torch
from torchvision import transforms

from jetbot_nav.data import (
    eval_transform,
    group_key,
    load_folder,
    load_split,
    make_loader,
    save_split,
    split_folder,
    split_indices,
    train_transform,
)

LABELS = [0] * 40 + [1] * 40 + [2] * 40
GROUPS = [f"image{i}" for i in range(120)]


def test_same_seed_gives_the_same_split():
    assert split_indices(LABELS, GROUPS, seed=7) == split_indices(LABELS, GROUPS, seed=7)
    assert split_indices(LABELS, GROUPS, seed=7) != split_indices(LABELS, GROUPS, seed=8)


def test_splits_cover_everything_once_and_are_balanced():
    split = split_indices(LABELS, GROUPS)
    assert sorted(split["train"] + split["val"] + split["test"]) == list(range(120))
    assert {name: len(indices) for name, indices in split.items()} == {
        "train": 84,
        "val": 18,
        "test": 18,
    }
    for indices in split.values():
        counts = [sum(LABELS[i] == c for i in indices) for c in range(3)]
        assert len(set(counts)) == 1


def test_images_of_one_scene_stay_together():
    groups = [f"scene{i % 40}" for i in range(120)]  # each scene has one image per class
    split = split_indices(LABELS, groups)
    scenes = {name: {groups[i] for i in indices} for name, indices in split.items()}
    assert not scenes["train"] & scenes["val"]
    assert not scenes["train"] & scenes["test"]
    assert not scenes["val"] & scenes["test"]


def test_group_key():
    assert group_key("data/stop/scene0012__stop.jpg") == "scene0012"
    assert group_key("data/stop/0a1b-uuid.jpg") == "0a1b-uuid"


def test_too_few_images_gives_a_clear_error():
    with pytest.raises(ValueError, match="too few"):
        split_indices([0, 0, 1, 1, 2, 2], ["a", "b", "c", "d", "e", "f"])


@pytest.mark.parametrize("val, test", [(0, 0.15), (0.15, 0), (0.6, 0.4)])
def test_bad_fractions_are_rejected(val, test):
    with pytest.raises(ValueError, match="fractions"):
        split_indices(LABELS, GROUPS, val, test)


def test_only_the_training_transform_changes_colors():
    def has_jitter(transform):
        return any(isinstance(t, transforms.ColorJitter) for t in transform.transforms)

    assert has_jitter(train_transform())
    assert not has_jitter(eval_transform())


def test_validation_and_test_images_are_never_augmented(tiny_dataset):
    folder = load_folder(tiny_dataset)
    loader = make_loader(folder, [0, 12, 25], training=False)
    first, second = next(iter(loader))[0], next(iter(loader))[0]
    assert torch.equal(first, second)
    train_loader = make_loader(folder, [0], training=True)
    assert not torch.equal(next(iter(train_loader))[0], next(iter(train_loader))[0])


def test_saved_split_can_be_loaded_again(tiny_dataset, tmp_path):
    folder = load_folder(tiny_dataset)
    split = split_folder(folder, 0.15, 0.15, seed=0)
    save_split(tmp_path / "split.json", folder, split)
    for name, indices in split.items():
        assert load_split(tmp_path / "split.json", folder, name) == indices


def test_wrong_class_folders_are_rejected(tmp_path):
    for name in ("blocked", "free"):
        (tmp_path / name).mkdir()
        (tmp_path / name / "x.jpg").write_bytes(b"")
    with pytest.raises(ValueError, match="must contain"):
        load_folder(tmp_path)
