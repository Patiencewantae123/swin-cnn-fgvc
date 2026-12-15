"""CUB-200-2011 dataset loader using the official train/test split."""

import os

import pandas as pd
import torchvision.transforms as transforms
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms import InterpolationMode


class CUB(Dataset):
    def __init__(self, root, train=True, img_size=510, crop_size=384):
        self.root = root
        self.train = train
        self.base_folder = "CUB_200_2011/images"
        self.load_metadata()

        normalize = transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))

        train_tf = [
            transforms.Resize((img_size, img_size), InterpolationMode.BILINEAR),
            transforms.RandomCrop((crop_size, crop_size)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomApply([transforms.GaussianBlur(kernel_size=(5, 5), sigma=(0.1, 5))], p=0.1),
            transforms.RandomAdjustSharpness(sharpness_factor=1.5, p=0.1),
            transforms.ToTensor(),
            normalize,
        ]
        test_tf = [
            transforms.Resize((img_size, img_size), InterpolationMode.BILINEAR),
            transforms.CenterCrop((crop_size, crop_size)),
            transforms.ToTensor(),
            normalize,
        ]
        self.transforms = transforms.Compose(train_tf if train else test_tf)

    def load_metadata(self):
        base = os.path.join(self.root, "CUB_200_2011")
        images = pd.read_csv(os.path.join(base, "images.txt"), sep=" ", names=["img_id", "filepath"])
        labels = pd.read_csv(os.path.join(base, "image_class_labels.txt"), sep=" ", names=["img_id", "target"])
        split = pd.read_csv(os.path.join(base, "train_test_split.txt"), sep=" ", names=["img_id", "is_training_img"])

        data = images.merge(labels, on="img_id").merge(split, on="img_id")
        self.data = data[data.is_training_img == int(self.train)]

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        sample = self.data.iloc[idx]
        path = os.path.join(self.root, self.base_folder, sample.filepath)
        target = sample.target - 1  # labels in the file are 1-indexed
        img = Image.open(path).convert("RGB")
        img = self.transforms(img)
        return img, target
