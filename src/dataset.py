import os
import cv2
import numpy as np
from pathlib import Path
from torch.utils.data import Dataset
from torchvision import transforms
from PIL import Image

class ReinhardNormalizer:
    def __init__(self, target_means, target_stds):
        self.target_means = np.array(target_means)
        self.target_stds = np.array(target_stds)
    def fit_transform(self,image):
        img_lab = cv2.cvtColor(np.array(image),cv2.COLOR_RGB2LAB).astype(np.float32)
        means = np.mean(img_lab,axis = (0,1))
        stds = np.std(img_lab,axis = (0,1))
        for i in range(3):
            img_lab[:, :, i] = ((img_lab[:, :, i] - means[i]) * (self.target_stds[i] / (stds[i] + 1e-6))) + self.target_means[i]

        img_lab = np.clip(img_lab, 0, 255).astype(np.uint8)
        return Image.fromarray(cv2.cvtColor(img_lab, cv2.COLOR_LAB2RGB))
class OSCCDataset(Dataset):
    """
    Custom PyTorch Dataset for loading 512x512 ORCHID Patches.
    """
    def __init__(self,root_dir,phase= 'train',transform = None,use_normalisation = True ):
        self.root_dir = Path(root_dir) / phase
        self.classes = ['normal','osmf','wdoscc','mdossc','pdossc'];
        self.image_paths = []
        self.labels = []
        self.normaliser = ReinhardNormalizer(
            target_means=[148.60, 169.30, 105.97], 
            target_stds=[41.56, 9.01, 6.67]
        )
        self.use_normalisation = use_normalisation
        self.transform = transform or transforms.Compose([
            transforms.Resize(256,256),
            transforms.ToTensor(),
            transforms.Normalize(mean = [0.5,0.5,0.5],std = [0.5,0.5,0.5])
        ])
        for class_idx,class_name in enumerate(self.classes):
            class_path = self.root_dir / class_name;
            if class_path.exists():
                for img_path in class_path.glob("*.png"):
                    self.image_paths.append(self.image_path)
                    self.labels.append(class_idx)
    def __len__(self):
        return len(self.image_paths)
    def __getitem__(self, index):
        img_path = self.image_paths[index]
        image = Image.open(img_path).convert("RGB")
        if self.use_normalisation:
            image = self.normaliser.fit_transform(image)
        if self.transform:
            image = self.transform(image)
        return image,self.labels[index]

    
