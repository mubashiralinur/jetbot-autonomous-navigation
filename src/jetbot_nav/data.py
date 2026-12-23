"""Image transforms and seeded train, validation and test splits."""

from __future__ import annotations

import json
import random
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path

from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms

from .model import IMAGE_SIZE, IMAGENET_MEAN, IMAGENET_STD
from .policy import CLASS_NAMES

SPLIT_NAMES = ("train", "val", "test")
Split = dict[str, list[int]]


def train_transform() -> transforms.Compose:
    """The 2022 transform: small random color changes, resize, normalize."""
    return transforms.Compose(
        [transforms.ColorJitter(0.1, 0.1, 0.1, 0.1), *eval_transform().transforms]
    )


def eval_transform() -> transforms.Compose:
    """The same transform without the random color changes."""
    return transforms.Compose(
        [
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )


def load_folder(root: str | Path) -> datasets.ImageFolder:
    """Open a dataset folder and check that it holds exactly the three class folders."""
    folder = datasets.ImageFolder(str(root))
    if tuple(folder.classes) != CLASS_NAMES:
        raise ValueError(
            f"{root} must contain the folders {list(CLASS_NAMES)}, found {folder.classes}"
        )
    return folder


def group_key(path: str | Path) -> str:
    """Images whose names share the text before '__' belong to one scene."""
    return Path(path).stem.split("__")[0]


def split_indices(
    labels: Sequence[int],
    groups: Sequence[str],
    val_fraction: float = 0.15,
    test_fraction: float = 0.15,
    seed: int = 42,
) -> Split:
    """Split image indices into train, validation and test sets.

    Images from one group always stay together. Groups that hold the same set of
    classes are shuffled and divided together, which keeps the classes balanced.
    """
    if val_fraction <= 0 or test_fraction <= 0 or val_fraction + test_fraction >= 1:
        raise ValueError("val and test fractions must be positive and add up to less than 1")

    members: dict[str, list[int]] = defaultdict(list)
    for index, group in enumerate(groups):
        members[group].append(index)

    buckets: dict[tuple[int, ...], list[str]] = defaultdict(list)
    for group in sorted(members):
        buckets[tuple(sorted({labels[i] for i in members[group]}))].append(group)

    rng = random.Random(seed)
    split: Split = {name: [] for name in SPLIT_NAMES}
    for classes in sorted(buckets):
        names = buckets[classes]
        n_val = max(1, round(len(names) * val_fraction))
        n_test = max(1, round(len(names) * test_fraction))
        if len(names) <= n_val + n_test:
            wanted = [CLASS_NAMES[c] for c in classes]
            raise ValueError(f"too few images or scenes to split for {wanted}: {len(names)}")
        rng.shuffle(names)
        parts = (names[n_val + n_test :], names[:n_val], names[n_val : n_val + n_test])
        for name, part in zip(SPLIT_NAMES, parts):
            split[name] += [i for group in part for i in members[group]]
    return {name: sorted(indices) for name, indices in split.items()}


def split_folder(
    folder: datasets.ImageFolder, val_fraction: float, test_fraction: float, seed: int
) -> Split:
    paths = [path for path, _ in folder.samples]
    return split_indices(
        folder.targets, [group_key(p) for p in paths], val_fraction, test_fraction, seed
    )


def save_split(path: str | Path, folder: datasets.ImageFolder, split: Split) -> None:
    """Record the file names in each split, so evaluation uses the same test images."""
    root = Path(folder.root)
    names = {
        name: [Path(folder.samples[i][0]).relative_to(root).as_posix() for i in indices]
        for name, indices in split.items()
    }
    Path(path).write_text(json.dumps(names, indent=1) + "\n")


def load_split(path: str | Path, folder: datasets.ImageFolder, name: str) -> list[int]:
    """Return the indices of one saved split, or raise if any of its files is missing."""
    root = Path(folder.root)
    index = {Path(p).relative_to(root).as_posix(): i for i, (p, _) in enumerate(folder.samples)}
    wanted = json.loads(Path(path).read_text())[name]
    missing = [f for f in wanted if f not in index]
    if missing:
        raise ValueError(
            f"{len(missing)} images from the saved split are missing, e.g. {missing[0]}"
        )
    return [index[f] for f in wanted]


class SplitDataset(Dataset):
    """One split of an ImageFolder with its own transform."""

    def __init__(self, folder: datasets.ImageFolder, indices: Sequence[int], transform) -> None:
        self.folder = folder
        self.indices = list(indices)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, item: int):
        path, label = self.folder.samples[self.indices[item]]
        return self.transform(self.folder.loader(path)), label


def make_loader(
    folder: datasets.ImageFolder,
    indices: Sequence[int],
    training: bool,
    batch_size: int = 16,
    num_workers: int = 0,
) -> DataLoader:
    """Only the training loader shuffles and applies the random color changes."""
    transform = train_transform() if training else eval_transform()
    dataset = SplitDataset(folder, indices, transform)
    return DataLoader(dataset, batch_size=batch_size, shuffle=training, num_workers=num_workers)
