import torch
from torch import nn
from  ddpm.time_embedding import timeembeddings
class Block(nn.Module):
    def __init__(self,in_channels,out_channels,time_emb_dim):
        super().__init__()
        self.conv1=nn.Conv2d(in_channels,
                            out_channels,
                             kernel_size=3,
                             padding=1)
        self.norm1=nn.BatchNorm2d(out_channels)
        self.act=nn.ReLU()
        self.time_mlp=nn.Linear(time_emb_dim,out_channels)
        self.Conv2=nn.Conv2d(out_channels,
                             out_channels,
                             kernel_size=3,
                             padding=1)
        self.norm2=nn.BatchNorm2d(out_channels)
    def forward(self,x,time_emb):
        h=self.conv1(x)
        h=self.norm1(h)
        h=self.act(h)
        time_out=self.time_mlp(time_emb)
        time_out=time_out[:,:,None,None]
        h=h+time_out
        h=self.Conv2(h)
        h=self.norm2(h)
        h=self.act(h)

        return h
class SimpleUnet(nn.Module):
    def __init__(self,image_channels=3,base_channels=64,time_emb_dim=128):
        super().__init__()
        self.time_mlp=nn.Sequential(
            timeembeddings(time_emb_dim),
            nn.Linear(time_emb_dim,time_emb_dim),
            nn.ReLU(),
            nn.Linear(time_emb_dim,time_emb_dim),
        )
        self.init_conv=nn.Conv2d(
            image_channels,
            base_channels,
            kernel_size=3,
            padding=1,
        )
        self.down1=Block(
            in_channels=base_channels,
            out_channels=base_channels*2,
            time_emb_dim=time_emb_dim,
        )
        self.down2=Block(
            in_channels=base_channels*2,
            out_channels=base_channels*4,
            time_emb_dim=time_emb_dim,
        )
        self.pool=nn.MaxPool2d(kernel_size=2)
        self.middle=Block(
            in_channels=base_channels*4,
            out_channels=base_channels*8,
            time_emb_dim=time_emb_dim,

        )
        self.up1=nn.ConvTranspose2d(
            base_channels*8,
            base_channels*4,
            kernel_size=2,
            stride=2,
        )
        self.up_block1=Block(
            in_channels=base_channels*8,
            out_channels=base_channels*4,
            time_emb_dim=time_emb_dim,

        )
        self.up2=nn.ConvTranspose2d(
            base_channels*4,
            base_channels*2,
            kernel_size=2,
            stride=2,
        )
        self.up_block2=Block(
            in_channels=base_channels*4,
            out_channels=base_channels*2,
            time_emb_dim=time_emb_dim,

        )
        self.final_conv=nn.Conv2d(
            base_channels*2,
            image_channels,
            kernel_size=1,
        )
    def forward(self,x,t):
        time_emb=self.time_mlp(t)
        x=self.init_conv(x)
        skip1=self.down1(x,time_emb)
        x=self.pool(skip1)
        skip2=self.down2(x,time_emb)
        x=self.pool(skip2)
        x=self.middle(x,time_emb)
        x=self.up1(x)
        x=torch.cat([x,skip2],dim=1)
        x=self.up_block1(x,time_emb)
        x=self.up2(x)
        x=torch.cat([x,skip1],dim=1)
        x=self.up_block2(x,time_emb)
        x=self.final_conv(x)
        return x
