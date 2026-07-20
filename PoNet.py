import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parameter import Parameter
from models.component.CrossA import Attention
from models.component.Resnet import ResNet
from models.component.newSSL import SSL

class Opti_Stage(nn.Module):
    def __init__(self,Resblock,hrms_channels,lrms_channels, hs_channels,down='maxpooling',up='bilinear',lre=0.2):
        """down: maxpooling,avgpooling, conv, nearest
            up: deconv, bilinear
        """
        super(Opti_Stage, self).__init__()
        self.up=up
        self.lre=lre
        self.down=down
        self.HR_Fi2 = self.convlayer(hs_channels,hrms_channels,3,1)
        self.HR_Fi2t = self.convlayer(hrms_channels,hs_channels,3,1)
        self.HRe=Attention(hs_channels)
        self.MHe=Attention(hs_channels)
        if down=='maxpooling':
            self.LR_down=nn.MaxPool2d(2)
        elif down=='avgpooling':
            self.LR_down=nn.AvgPool2d(2)
        elif down=='conv':
            self.LR_down=self.convlayer(hs_channels,hs_channels,3,2)
        elif down=='nearest':
            self.LR_down=0
        elif down=='bilinear':
            self.LR_down=0
        else:
            print('Without this type of downsampling!')
        if up=='deconv':
            self.LR_up=self.deconvlayer(lrms_channels,lrms_channels,2,2)
        elif up=='bilinear':
            self.LR_up=nn.Upsample(scale_factor=2,mode='bilinear')
        elif up == 'pixelshuffle':
            self.LR_up=self.convlayer(lrms_channels,lrms_channels*2*2,3,1)
            self.LR_up.add_module('ps', nn.PixelShuffle(2))
        else:
            print('Without this type of Upsampling!')
        self.LR_Fi1 = self.convlayer(hs_channels,lrms_channels,3,1)
        self.LR_Fi1t = self.convlayer(lrms_channels,hs_channels,3,1)
        self.LRe = Attention(hs_channels)
        self.MLe=Attention(hs_channels)
        self.Prior=Prior_Net(Resblock,hs_channels,lre)
        self.Prioreu=Attention(hs_channels)
        self.Xkeu=Attention(hs_channels)

    def convlayer(self, in_channels, out_channels, kernel_size,stride):
        pader = nn.ReplicationPad2d(int((kernel_size - 1) / 2))
        conver = nn.Conv2d(in_channels, out_channels, kernel_size, stride=stride, padding=0, bias=True)
        Lrelu = nn.LeakyReLU(self.lre, inplace=True)
        layers = filter(lambda x: x is not None, [pader, conver, Lrelu])
        return nn.Sequential(*layers)

    def deconvlayer(self, in_channels, out_channels, kernel_size,stride):
        pader = nn.ReplicationPad2d(kernel_size - 2)
        conver = nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride=stride, padding=0, bias=True)
        Lrelu = nn.LeakyReLU(self.lre, inplace=True)
        layers = filter(lambda x: x is not None, [pader, conver, Lrelu])
        return nn.Sequential(*layers)

    def forward(self, X,Mh):
        euXk=self.Xkeu(X)
        Xkfi2=self.HR_Fi2(X)
        Xkfi2fi2t=self.HR_Fi2t(Xkfi2)
        Mhfi2t=self.HR_Fi2t(Mh)
        eMhfi2t=self.MHe(Mhfi2t)
        eXkfi2fi2t=self.HRe(Xkfi2fi2t)
        if self.down=='nearest':
            DXk=F.interpolate(X,scale_factor=0.5)
        elif self.down=='bilinear':
            DXk=F.interpolate(X,scale_factor=0.5,mode='bilinear')
        else:
            DXk=self.LR_down(X)
        DXkfi1=self.LR_Fi1(DXk)
        DtDXkfi1=self.LR_up(DXkfi1)
        DtDXkfi1fi1t=self.LR_Fi1t(DtDXkfi1)
        eDtDXkfi1fi1t=self.LRe(DtDXkfi1fi1t)
        Zk=self.Prior(X)
        euZk=self.Prioreu(Zk)
        Xnew=X-euXk-eDtDXkfi1fi1t+eMhfi2t-eXkfi2fi2t+euZk
        return Xnew

class Prior_Net(nn.Module):
    def __init__(self,block_n,n_channels,lre=0.2):
        super(Prior_Net, self).__init__()
        self.lre=lre
        self.conv1 = nn.Conv2d(n_channels,n_channels,3,padding=1)
        self.res=ResNet(block_n,n_channels,16,n_channels,self.lre)

    def forward(self, x):
        feature=self.conv1(x)
        output=self.res(feature)
        return output

class HR_Net(nn.Module):
    def __init__(self,hrms_channels, hs_channels,lre=0.2):
        super(HR_Net, self).__init__()
        self.lre = lre
        self.HR_Fi2t = self.convlayer(hrms_channels,hs_channels,3,1)
        self.HRe = Attention(hs_channels)

    def convlayer(self, in_channels, out_channels, kernel_size,stride):
        pader = nn.ReplicationPad2d(int((kernel_size - 1) / 2))
        conver = nn.Conv2d(in_channels, out_channels, kernel_size, stride=stride, padding=0, bias=True)
        Lrelu = nn.LeakyReLU(self.lre, inplace=True)
        layers = filter(lambda x: x is not None, [pader, conver, Lrelu])
        return nn.Sequential(*layers)

    def forward(self, x):
        Mhfi2t = self.HR_Fi2t(x)
        eMhfi2t=self.HRe(Mhfi2t)
        return eMhfi2t

class PoNet(nn.Module):
    def __init__(self, Resblock,hrms_channels,lrms_channels, hs_channels,down='maxpooling',up='bilinear',lre=0.2):
        super(PoNet, self).__init__()
        self.IRN_HR=HR_Net(hrms_channels, hs_channels,lre=lre)
        self.lre=lre
        self.OS1 = Opti_Stage(Resblock,hrms_channels,lrms_channels, hs_channels, down=down, up=up,lre=lre)
        self.fusion1 = self.convlayer(2 * hs_channels, hs_channels, 1, 1)
        self.fusion2 = self.convlayer(3 * hs_channels, hs_channels, 1, 1)
        self.fusion3 = self.convlayer(4 * hs_channels, hs_channels, 1, 1)
        self.fusion4 = self.convlayer(5 * hs_channels, hs_channels, 1, 1)
        self.fusion5 = self.convlayer(6 * hs_channels, hs_channels, 1, 1)
        self.fusion6 = self.convlayer(7 * hs_channels, hs_channels, 1, 1)
        self.fusion7 = self.convlayer(8 * hs_channels, hs_channels, 1, 1)
        self.fusion8 = self.convlayer(9 * hs_channels, hs_channels, 1, 1)
        self.OS2 = Opti_Stage(Resblock,hrms_channels,lrms_channels, hs_channels, down=down, up=up,lre=lre)
        self.OS3 = Opti_Stage(Resblock,hrms_channels,lrms_channels, hs_channels, down=down, up=up,lre=lre)
        self.OS4 = Opti_Stage(Resblock,hrms_channels,lrms_channels, hs_channels, down=down, up=up,lre=lre)
        self.OS5 = Opti_Stage(Resblock,hrms_channels,lrms_channels, hs_channels, down=down, up=up,lre=lre)
        self.OS6 = Opti_Stage(Resblock,hrms_channels,lrms_channels, hs_channels, down=down, up=up,lre=lre)
        self.OS7 = Opti_Stage(Resblock,hrms_channels,lrms_channels, hs_channels, down=down, up=up,lre=lre)
        self.OS8 = Opti_Stage(Resblock,hrms_channels,lrms_channels, hs_channels, down=down, up=up,lre=lre)
        self.OS9 = Opti_Stage(Resblock,hrms_channels,lrms_channels, hs_channels, down=down, up=up,lre=lre)

    def convlayer(self, in_channels, out_channels, kernel_size,stride):
        pader = nn.ReplicationPad2d(int((kernel_size - 1) / 2))
        conver = nn.Conv2d(in_channels, out_channels, kernel_size, stride=stride, padding=0, bias=True)
        Lrelu = nn.LeakyReLU(self.lre, inplace=True)
        layers = filter(lambda x: x is not None, [pader, conver, Lrelu])
        return nn.Sequential(*layers)

    def forward(self,Mh):
        X0_HR=self.IRN_HR(Mh)
        self.X1 = self.OS1(X0_HR, Mh)
        self.X2in=torch.cat((X0_HR,self.X1),1)
        X2in=self.fusion1(self.X2in)
        self.X2 = self.OS2(X2in, Mh)
        self.X3in = torch.cat((self.X2in, self.X2), 1)
        X3in = self.fusion2(self.X3in)
        self.X3 = self.OS3(X3in, Mh)
        self.X4in = torch.cat((self.X3in, self.X3), 1)
        X4in = self.fusion3(self.X4in)
        self.X4 = self.OS4(X4in, Mh)
        self.X5in = torch.cat((self.X4in, self.X4), 1)
        X5in = self.fusion4(self.X5in)
        self.X5 = self.OS5(X5in, Mh)
        self.X6in = torch.cat((self.X5in, self.X5), 1)
        X6in = self.fusion5(self.X6in)
        self.X6 = self.OS6(X6in, Mh)
        self.X7in = torch.cat((self.X6in, self.X6), 1)
        X7in = self.fusion6(self.X7in)
        self.X7 = self.OS7(X7in, Mh)
        self.X8in = torch.cat((self.X7in, self.X7), 1)
        X8in = self.fusion7(self.X8in)
        self.X8 = self.OS8(X8in, Mh)
        self.X9in = torch.cat((self.X8in, self.X8), 1)
        X9in = self.fusion8(self.X9in)
        X9 = self.OS9(X9in, Mh)
        return X9
