import torch.nn as nn
import torch

class SSL(nn.Module):
    def __init__(self,in_channels,midf=64,out_channels=31,lre=0.2):
        super(SSL, self).__init__()
        self.lre=lre
        self.conv1 = self.convlayer(in_channels,midf,3)
        self.conv2 = nn.Conv2d(midf, out_channels, 3, stride=1,padding=1, bias=True)
        self.conv3 = self.convlayer(out_channels,out_channels,1)
        self.Lrelu = nn.LeakyReLU(self.lre, inplace=True)

    def convlayer(self, in_channels, out_channels, kernel_size):
        pader = nn.ReplicationPad2d(int((kernel_size - 1) / 2))
        conver = nn.Conv2d(in_channels, out_channels, kernel_size, stride=1, padding=0, bias=True)
        Lrelu = nn.LeakyReLU(self.lre, inplace=True)
        layers = filter(lambda x: x is not None, [pader, conver, Lrelu])
        return nn.Sequential(*layers)

    def forward(self, x):
        self.out1 = self.conv1(x)
        self.out2 = self.conv2(self.out1)
        residuals=torch.add(x,self.out2)
        self.residuals=self.Lrelu(residuals)
        output=self.conv3(self.residuals)
        return output
