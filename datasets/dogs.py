"""Stanford Dogs with the official split (12,000 / 8,580 images, 120 classes).

Expects Images/ from images.tar and train_list.mat / test_list.mat from lists.tar.
"""

import os

from datasets.common import ImageListDataset


class StanfordDogs(ImageListDataset):
    def __init__(self, root, train=True, img_size=510, crop_size=384):
        from scipy.io import loadmat  # imported here so the other datasets do not need scipy

        base = os.path.join(root, "StanfordDogs")
        mat = loadmat(os.path.join(base, "train_list.mat" if train else "test_list.mat"))
        files = [str(f[0][0]) for f in mat["file_list"]]   # e.g. n02085620-Chihuahua/n02085620_5927.jpg
        labels = [int(v) - 1 for v in mat["labels"].ravel()]  # 1-indexed in the file

        names = {}
        for f, label in zip(files, labels):
            names[label] = f.split("/")[0].split("-", 1)[1]   # folder name without the WordNet id
        class_names = [names[i] for i in range(len(names))]

        samples = [(os.path.join(base, "Images", f), label) for f, label in zip(files, labels)]
        super().__init__(samples, class_names, train, img_size, crop_size)
