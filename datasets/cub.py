"""CUB-200-2011 with the official train/test split (5,994 / 5,794 images, 200 classes)."""

import os

from datasets.common import ImageListDataset, read_split_files


class CUB(ImageListDataset):
    def __init__(self, root, train=True, img_size=510, crop_size=384):
        base = os.path.join(root, "CUB_200_2011")
        samples, class_names = read_split_files(base, "images", train)
        super().__init__(samples, class_names, train, img_size, crop_size)
