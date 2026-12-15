"""Oxford Flowers-102 with the official split: 1,020 training ("trnid") and 6,149 test ("tstid")
images, 102 classes. The validation split is not used. torchvision downloads the files into
<root>/flowers-102/ on first use.
"""

from torch.utils.data import Dataset

from datasets.common import build_transform


class Flowers102(Dataset):
    num_classes = 102

    def __init__(self, root, train=True, img_size=510, crop_size=384, download=True):
        from torchvision.datasets import Flowers102 as TorchvisionFlowers102

        self.train = train
        self.data = TorchvisionFlowers102(root, split="train" if train else "test",
                                          transform=build_transform(train, img_size, crop_size),
                                          download=download)
        self.class_names = [f"flower_{i + 1:03d}" for i in range(self.num_classes)]

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx]  # (image, label), label counted from 0
