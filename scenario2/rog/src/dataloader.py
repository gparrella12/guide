import os
import math
import pickle
import numpy as np
from PIL import Image

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import torch.nn.functional as F
import torchvision.transforms as T
from torch.optim.optimizer import Optimizer
import json
from torchvision.datasets.folder import default_loaders

class ImageDataset(Dataset):
    def __init__(self, root_dir, datapair, transform):
        self.root_dir = root_dir
        self.datapair = datapair
        self.transform = transform

    def __getitem__(self, index):
        
        img_name = os.path.join(self.root_dir, self.datapair[index][0], 
                       self.datapair[index][1])
        img = Image.open(img_name).convert('RGB')

        img = self.transform(img)

        return img, self.datapair[index][2]

    def __len__(self):
        return len(self.datapair)
    
class UserDataset(Dataset):
    def __init__(self, images, labels, type_="mnist"):
        """Construct a user train_dataset and convert ndarray 
        """
        if min(labels) < 0:
            labels = (labels).reshape((-1,1)).astype(np.float32)
        else:
            labels = (labels).astype(np.int64)

        self.images = torch.from_numpy(images)
        self.labels = torch.from_numpy(labels)
        self.num_samples = images.shape[0]

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        image = self.images[idx]
        label = self.labels[idx] 
        return image, label
    

class VGGFace2(Dataset):
    def __init__(
        self,
        train=True,
        transform=None,
        target_transform=None,
        root="insert_path",
        **kwargs,
    ):
        self.root = root
        self.transform = transform
        self.target_transform = target_transform
        if train:
            self.classes = sorted(os.listdir(self.root))[:1000]
        else:
            self.classes = sorted(os.listdir(self.root))[1000:][:1000]
        self.class_to_idx = {cls_name: idx for idx, cls_name in enumerate(self.classes)}
        self.files = []
        self.labels = []

        for class_dir in self.classes:
            class_path = os.path.join(self.root, class_dir)
            for img_name in os.listdir(class_path):
                self.files.append(os.path.join(class_path, img_name))
                self.labels.append(self.class_to_idx[class_dir])

    def __len__(self):
        return len(self.files)
    
    def __getitem__(self, index):
        img_path = self.files[index]
        label = self.labels[index]
        image = default_loader(img_path)

        if self.transform:
            image = self.transform(image)
        if self.target_transform:
            label = self.target_transform(label)

        return image, label

####################################################################################################################  
def fetch_trainloader(config, shuffle=True):
    """Loads dataset and returns corresponding data loader."""
    transform = T.Compose([
        T.Resize(config.sample_size),
        T.ToTensor(),
    ])
    
    with open(os.path.join(config.train_data_dir, "datapair.dat"), "rb") as fp:
        record = pickle.load(fp)

    datapair = record["data_pair"]
    root_dir = record["root"]
    dataset = ImageDataset(root_dir, datapair, transform)
    data_loader = DataLoader(dataset=dataset, batch_size=config.batch_size, shuffle=shuffle, num_workers=1, drop_last=True)

    return data_loader

def my_fetch_trainloader(config, shuffle=True):
    """Loads dataset and returns corresponding data loader."""
    transform = T.Compose([
        T.Resize(config.sample_size),
        T.ToTensor(),
    ])
    
    elif config.dataset == "vggface2" and config.train:
        dataset = VGGFace2(train=True, transform=transform)
    elif config.dataset == "vggface2" and not config.train:
        dataset = VGGFace2(train=False, transform=transform)
        
    data_loader = DataLoader(dataset=dataset, batch_size=config.batch_size, shuffle=shuffle, num_workers=1, drop_last=True)

    return data_loader