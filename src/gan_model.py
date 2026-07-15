import torch
import torch.nn as nn
class Generator(nn.Module):
    """ 
        13-Layer Conditional Generator based on the clinical dcGAN baseline.
    Output: Synthetic 256x256 H&E Patch
    """
    def __init__(self,noise_dim = 128,num_classes= 5,features_g = 64):
        super(Generator,self).__init__()        
        self.label_emb = nn.Embedding(num_classes,num_classes)
        self.init_proj = nn.Sequential(
            nn.Linear(noise_dim+num_classes,features_g*16*8*8),
            nn.BatchNorm1d(features_g*16*8*8),
            nn.ReLU(True)
        )
        self.features_g=features_g
        self.up_blocks = nn.Sequential(
            nn.ConvTranspose2d(self.features_g * 16, self.features_g * 8, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(self.features_g * 8),
            nn.ReLU(True),
            
            nn.ConvTranspose2d(self.features_g * 8, self.features_g * 4, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(self.features_g * 4),
            nn.ReLU(True),
            
            nn.ConvTranspose2d(self.features_g * 4, self.features_g * 2, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(self.features_g * 2),
            nn.ReLU(True),
            
            nn.ConvTranspose2d(self.features_g * 2, self.features_g, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(self.features_g),
            nn.ReLU(True),
            nn.ConvTranspose2d(self.features_g, 3, kernel_size=4, stride=2, padding=1),
            nn.Tanh() 
        
        )
    def forward(self,noise,labels):
        c = self.label_emb(labels)
        x = torch.cat([noise,c],dim = 1)
        x = self.init_proj(x)
        x = x.view(-1,self.features_g*16,8,8)
        return self.up_blocks(x)
class Critic(nn.Module):
    """
    12-Layer Conditional Discriminator (Critic for WGAN-GP).
    """
    def __init__(self, features_d=64, num_classes = 5):
        super(Critic,self).__init__()
        self.label_emb = nn.Embedding(num_classes,256*256)
        self.model = nn.Sequential(
            nn.Conv2d(4, features_d, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            
            nn.Conv2d(features_d, features_d * 2, kernel_size=4, stride=2, padding=1),
            nn.LayerNorm([features_d * 2, 64, 64]), 
            nn.LeakyReLU(0.2, inplace=True),
            
            nn.Conv2d(features_d * 2, features_d * 4, kernel_size=4, stride=2, padding=1),
            nn.LayerNorm([features_d * 4, 32, 32]),
            nn.LeakyReLU(0.2, inplace=True),
            
            nn.Conv2d(features_d * 4, features_d * 8, kernel_size=4, stride=2, padding=1),
            nn.LayerNorm([features_d * 8, 16, 16]),
            nn.LeakyReLU(0.2, inplace=True),
            
            nn.Conv2d(features_d * 8, features_d * 16, kernel_size=4, stride=2, padding=1),
            nn.LayerNorm([features_d * 16, 8, 8]),
            nn.LeakyReLU(0.2, inplace=True),
            
            nn.Flatten(),
            nn.Linear(features_d * 16 * 8 * 8, 1)
        )

    def forward(self, img, labels):
        c = self.label_emb(labels).view(labels.size(0),1,256,256)
        x = torch.cat([img,c],dim = 1)
        return self.model(x)





