import math
import torch
from torch import nn
import torch.nn.functional as F


class timeembeddings(nn.Module):
    def __init__(self,dim):
        super().__init__()
        self.dim=dim
    def forward(self,time):
        device=time.device
        halfdim=self.dim//2
        frequencies=torch.exp(torch.arange(halfdim,device=device)*(-math.log(10000)/(halfdim-1)))
        embeddings=time[:,None].float()*frequencies[None,:]
        embeddings=torch.cat([embeddings.sin(),embeddings.cos()],dim=-1)
        if self.dim%2==1:
            embeddings=F.pad(embeddings,(0,1))
        return  embeddings

