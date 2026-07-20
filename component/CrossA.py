import torch
import torch.nn as nn

class Attention(nn.Module):
    def __init__(self, n_channels):
        super(Attention, self).__init__()
        self.channel_conv1 = nn.Conv2d(n_channels, n_channels, 1, stride=1, padding=0, bias=True)
        self.channel_conv2 = nn.Conv2d(n_channels, n_channels, 1, stride=1, padding=0, bias=True)
        self.fw=nn.Conv1d(n_channels,1,3,stride=1, padding=1)
        self.Lrelu=nn.LeakyReLU(0.2, inplace=True)
        self.sigmoid=nn.Sigmoid()
        self.softmax=nn.Softmax(dim=1)

    def forward(self, x):
        channel1 = self.Lrelu(self.channel_conv1(x))
        channel2 = self.Lrelu(self.channel_conv2(x))
        self.channel_weight =torch.einsum('bchw,bmhw->bcm', [channel1, channel2])
        weight=self.fw(self.channel_weight)
        self.weight=self.softmax(weight).squeeze(1).unsqueeze(2).unsqueeze(3)
        out =torch.mul(self.weight,x)
        return out