import torch
from torch import nn
from torchvision.models import mobilenet_v3_small

def backbone():
    net=mobilenet_v3_small()
    net.load_state_dict(torch.load('model.pth',map_location='cpu',weights_only=True))
    net.classifier=nn.Identity()
    return net.eval().requires_grad_(False)

class Fusion(nn.Module):
    def __init__(self,mode='gate'):
        super().__init__()
        self.mode=mode
        self.visual=nn.Sequential(nn.Linear(576,128),nn.LayerNorm(128))
        self.touch=nn.Sequential(nn.Conv1d(1,32,9,4,4),nn.BatchNorm1d(32),nn.ReLU(),
            nn.Conv1d(32,64,7,3,3),nn.BatchNorm1d(64),nn.ReLU(),nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),nn.Linear(64,128),nn.LayerNorm(128))
        if mode=='gate': self.gate=nn.Sequential(nn.Linear(256,1),nn.Sigmoid())
        self.out=nn.Linear(256 if mode=='concat' else 128,108)
    def forward(self,x,y):
        if self.mode=='vision': return self.out(self.visual(x))
        if self.mode=='touch': return self.out(self.touch(y))
        v,t=self.visual(x),self.touch(y)
        both=torch.cat([v,t],1)
        if self.mode=='concat': return self.out(both)
        a=self.gate(both) if self.mode=='gate' else .5
        return self.out(a*v+(1-a)*t)

if __name__=='__main__':
    device='cuda' if torch.cuda.is_available() else 'cpu'
    x=backbone().to(device)(torch.randn(4,3,224,224,device=device))
    y=torch.randn(4,1,2048,device=device)
    for mode in ['vision','touch','concat','average','gate']:
        model=Fusion(mode).to(device)
        logits=model(x,y)
        loss=nn.functional.cross_entropy(logits,torch.arange(4,device=device))
        loss.backward()
        assert torch.isfinite(loss) and logits.shape==(4,108)
        print(device,mode,'OK')
