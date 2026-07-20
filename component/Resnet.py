import torch.nn as nn

class Resblock(nn.Module):
    def __init__(self,in_channels,mid=64,out_channels=2,lre=0.2):
        super(Resblock, self).__init__()
        self.lre=lre
        self.conv1 = nn.Conv2d(in_channels, mid, 1, bias=True)
        self.conv2 = self.convlayer(mid,mid,3)
        self.conv3 = nn.Conv2d(mid, out_channels, 1, bias=True)
        self.Lrelu=nn.LeakyReLU(self.lre, inplace=True)

    def convlayer(self, in_channels, out_channels, kernel_size):
        pader = nn.ReplicationPad2d(int((kernel_size - 1) / 2))
        conver = nn.Conv2d(in_channels, out_channels, kernel_size, stride=1, padding=0, bias=True)
        Lrelu = nn.LeakyReLU(self.lre, inplace=True)
        layers = filter(lambda x: x is not None, [pader, conver, Lrelu])
        return nn.Sequential(*layers)

    def forward(self, x):
        out1 = self.Lrelu(self.conv1(x))
        out2=self.conv2(out1)
        residuals = self.conv3(out2)
        out=residuals+x
        return self.Lrelu(out)

class ResNet(nn.Module):
    def __init__(self, n,in_channels, mid=64, out_channels=2,lre=0.2):
        super(ResNet, self).__init__()
        self.lre=lre
        self.conv = self.reslayer(n,in_channels,mid,out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 1, bias=True)
        self.Lrelu = nn.LeakyReLU(0.2, inplace=True)

    def reslayer(self, n,in_channels, mid,out_channels):
        main = nn.Sequential()
        for i in range(n):
            name='Res'+str(i)
            conv=Resblock(in_channels,mid,out_channels,self.lre)
            main.add_module(name,conv)
        return main

    def forward(self, x):
        out1 = self.conv(x)
        residuals = self.conv2(out1)
        out = residuals + x
        return self.Lrelu(out)
