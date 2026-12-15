"""NA-Birds with the official train/test split (23,929 / 24,633 images, 555 classes).

The files use the same layout as CUB-200-2011. Only the 555 leaf classes that label
images are used; classes.txt also lists the parent nodes of the hierarchy.
"""

import os

from datasets.common import ImageListDataset, read_split_files


class NABirds(ImageListDataset):
    def __init__(self, root, train=True, img_size=510, crop_size=384):
        base = os.path.join(root, "nabirds")
        samples, class_names = read_split_files(base, "images", train)
        super().__init__(samples, class_names, train, img_size, crop_size)
