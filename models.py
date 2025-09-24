#
# Wide Residual Networks, https://arxiv.org/pdf/1605.07146
# Alternative to Imagenet, https://arxiv.org/pdf/1707.08819
# Resnet blog, https://d2l.ai/chapter_convolutional-modern/resnet.html
# Wide resnet blog, https://prince-canuma.medium.com/wide-residual-nets-why-deeper-isnt-always-better-f2a02947dca3
# DIEM, https://arxiv.org/pdf/2407.08623
# 

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint_sequential

class WideBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(WideBlock, self).__init__()
        self.conv1      = nn.Conv2d(in_channels , out_channels, 3, stride=1, padding=1)
        self.conv2      = nn.Conv2d(out_channels, out_channels, 3, stride=1, padding=1)
        self.conv_match = nn.Conv2d(in_channels , out_channels, 1, stride=1, padding=0)
        self.bn1        = nn.BatchNorm2d(in_channels)
        self.bn2        = nn.BatchNorm2d(out_channels)
        self.dropout    = nn.Dropout(p=0.25)

    def forward(self, x):
        # NOTE: different to Wide Residual Network
        # x = self.bn1(x)
        # x = F.relu(x)
        # y = self.conv1(x)
        # ...
        
        y = self.bn1(x)
        y = F.relu(y)
        y = self.conv1(y)

        y = self.dropout(y)

        y = self.bn2(y)
        y = F.relu(y)
        y = self.conv2(y)

        x = self.conv_match(x) + y

        return x

class ConvolutionalBase(nn.Module):
    def __init__(self, n, k=1):
        super(ConvolutionalBase, self).__init__()
        assert n >= 1

        self.conv1 = nn.Conv2d(3, 16, 3, stride=1, padding=1)
        
        self.blocks1 = nn.ModuleList([])
        self.blocks2 = nn.ModuleList([])
        self.blocks3 = nn.ModuleList([])

        self.blocks1.append(WideBlock(int(16  ),int(16*k)))
        self.blocks2.append(WideBlock(int(16*k),int(32*k)))
        self.blocks3.append(WideBlock(int(32*k),int(64*k)))

        for i in range(1, n):
            self.blocks1.append(WideBlock(int(16*k),int(16*k)))
            self.blocks2.append(WideBlock(int(32*k),int(32*k)))
            self.blocks3.append(WideBlock(int(64*k),int(64*k)))

    def forward(self, x):
        x = F.relu(x)
        x = self.conv1(x)

        x = checkpoint_sequential(self.blocks1, 2, x, use_reentrant=False)
        x = F.max_pool2d(x, 2)

        x = checkpoint_sequential(self.blocks2, 2, x, use_reentrant=False)
        x = F.max_pool2d(x, 2)

        x = checkpoint_sequential(self.blocks3, 2, x, use_reentrant=False)

        # NOTE: no batch normalization
        x = F.relu(x)
        x = F.avg_pool2d(x, 8, 1, 0)

        return x

class DefaultNet(nn.Module):
    def __init__(self):
        super(DefaultNet, self).__init__()
        self.base = ConvolutionalBase(6, k=4)
        self.fc1 = nn.Linear(256, 1000)

    def forward(self, x):
        x = self.base(x)
        x = torch.flatten(x, 1)
        x = self.fc1(x)
        return x
 
class DIEMNet(nn.Module):
    def __init__(self):
        super(DIEMNet, self).__init__()
        self.base = ConvolutionalBase(6, k=4)
        self.W1 = nn.Parameter(torch.empty((1000, 256)))
        self.b1 = nn.Parameter(torch.empty((1000)))
        nn.init.kaiming_uniform_(self.W1)
        nn.init.uniform_(self.b1)

    def forward(self, x):
        x = self.base(x)
        x = torch.flatten(x, 1)

        x = torch.cdist(x, self.W1)
        x = ((x.max() - x.min()) / x.var()) * (x - x.mean())
        x = (x + self.b1)

        return x

class InteractionNet(nn.Module):
    def __init__(self):
        super(InteractionNet, self).__init__()
        self.base = ConvolutionalBase(6, k=4)
        self.fc1 = nn.Linear(256, 1000)

    def forward(self, x):
        x = self.base(x)
        x = torch.flatten(x, 1)

        x = F.relu(x)

        # You CANNOT give zero values to logarithms! Make sure adjustment
        # matches the activation function.
        y = self.fc1(x)
        x = torch.log(x + 1.0)
        x = self.fc1(x)
        x = torch.exp(x) - 1.0 - y 

        return x

class SubspaceNet(nn.Module):
    def __init__(self):
        super(SubspaceNet, self).__init__()
        self.base = ConvolutionalBase(6, k=4)

        self.s1 = nn.Parameter(torch.empty((4, 32, 8, 8)))
        self.s2 = nn.Parameter(torch.empty((32, 1000, 8)))
        self.b1 = nn.Parameter(torch.empty((4, 32, 8)))
        self.b2 = nn.Parameter(torch.empty((1000)))

        nn.init.kaiming_uniform_(self.s1)
        nn.init.kaiming_uniform_(self.s2)
        nn.init.uniform_(self.b1)
        nn.init.uniform_(self.b2)

    def forward(self, x):
        x = self.base(x)

        x = x.flatten(1).reshape(-1, 32, 8)

        for i in range(self.s1.size(0)):
            y = torch.einsum('...pi,pij->...pi', x, self.s1[i])
            x = x + F.relu(y + self.b1[i])

        x = torch.einsum('...pi,pji->...pj', x, self.s2)
        x = x.sum(1)
        x = x + self.b2

        return x
