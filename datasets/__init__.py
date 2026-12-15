from datasets.cub import CUB
from datasets.dogs import StanfordDogs
from datasets.flowers import Flowers102
from datasets.nabirds import NABirds

DATASETS = {
    "cub": CUB,            # CUB-200-2011
    "nabirds": NABirds,    # NA-Birds
    "dogs": StanfordDogs,  # Stanford Dogs
    "flowers": Flowers102, # Oxford Flowers-102
}


def build_dataset(name, root, train):
    return DATASETS[name](root=root, train=train)
