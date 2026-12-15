"""Image transforms and the (path, label) dataset shared by all four datasets."""

import os

import torchvision.transforms as transforms
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms import InterpolationMode

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def build_transform(train, img_size=510, crop_size=384, normalize=True):
    """Resize to img_size, then a random (train) or center (test) crop of crop_size."""
    tf = [transforms.Resize((img_size, img_size), InterpolationMode.BILINEAR)]
    if train:
        tf += [
            transforms.RandomCrop((crop_size, crop_size)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomApply([transforms.GaussianBlur(kernel_size=(5, 5), sigma=(0.1, 5))], p=0.1),
            transforms.RandomAdjustSharpness(sharpness_factor=1.5, p=0.1),
        ]
    else:
        tf.append(transforms.CenterCrop((crop_size, crop_size)))
    tf.append(transforms.ToTensor())
    if normalize:
        tf.append(transforms.Normalize(mean=MEAN, std=STD))
    return transforms.Compose(tf)


class ImageListDataset(Dataset):
    """Images given as (path, label) pairs, labels counted from 0."""

    def __init__(self, samples, class_names, train=True, img_size=510, crop_size=384):
        self.samples = samples
        self.class_names = class_names
        self.num_classes = len(class_names)
        self.train = train
        self.transforms = build_transform(train, img_size, crop_size)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, target = self.samples[idx]
        img = Image.open(path).convert("RGB")
        return self.transforms(img), target


def read_split_files(base, image_dir, train):
    """Read the metadata format shared by CUB-200-2011 and NA-Birds.

    base holds images.txt, image_class_labels.txt, train_test_split.txt and classes.txt.
    Class ids are mapped to 0..N-1 in sorted order (NA-Birds ids are not contiguous; for CUB
    this is the same as id - 1).
    """
    def read(name):
        with open(os.path.join(base, name), encoding="utf-8") as f:
            return dict(line.strip().split(" ", 1) for line in f if line.strip())

    paths = read("images.txt")
    labels = {k: int(v) for k, v in read("image_class_labels.txt").items()}
    split = read("train_test_split.txt")
    names = {int(k): v for k, v in read("classes.txt").items()}

    class_ids = sorted(set(labels.values()))
    index = {cid: i for i, cid in enumerate(class_ids)}
    flag = "1" if train else "0"
    samples = [(os.path.join(base, image_dir, paths[i]), index[labels[i]])
               for i in paths if split[i].strip() == flag]
    class_names = [names[cid] for cid in class_ids]
    return samples, class_names
