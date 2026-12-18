"""Small controlled comparison: identical pair head, with/without attention bias."""
import os
import torch
from torch import nn
import numpy as np
from pilot import scene,features,evaluate,data

class LinkNet(nn.Module):
    def __init__(self,bias=True):
        super().__init__()
        self.use_bias=bias
        self.embed=nn.Linear(4,32)
        self.layers=nn.ModuleList(nn.TransformerEncoderLayer(
            32,4,64,dropout=0.,batch_first=True) for _ in range(2))
        self.bias=nn.Sequential(nn.Linear(5,16),nn.GELU(),nn.Linear(16,4))
        self.head=nn.Sequential(nn.Linear(69,64),nn.GELU(),nn.Linear(64,1))
        self.stop=nn.Linear(32,1)

    def forward(self,x,g,same):
        h=self.embed(x)
        f=torch.cat([g,same.float().unsqueeze(-1)],-1)
        mask=self.bias(f).permute(0,3,1,2).flatten(0,1)
        # Keep identical initial parameters in both variants.
        for layer in self.layers:
            h=layer(h,src_mask=mask if self.use_bias else None)
        a,b=h[:,:,None],h[:,None,:]
        s=self.head(torch.cat([a+b,abs(a-b),f],-1)).squeeze(-1)
        return torch.cat([s.masked_fill(same,-1e6), self.stop(h)],-1)

def batch(seeds,hard=False):
    x,m,y=map(np.stack,zip(*(scene(seed,hard) for seed in seeds)))
    g=np.stack([features(row) for row in x])
    return (torch.Tensor(x),torch.Tensor(g),torch.tensor(m),
            torch.tensor(np.where(y.any(-1),y.argmax(-1),x.shape[1])))

class Adapter:
    def __init__(self,model,seeds,hard):
        self.model,self.seeds,self.hard=model,seeds,hard
    @torch.no_grad()
    def predict_proba(self,f):
        x,g,m,_=batch(self.seeds,self.hard)
        z=self.model(x,g,m)
        scores=z[:,:,:-1]-(z[:,:,-1:]+z[:,:,-1:].transpose(1,2))/2
        keep=torch.triu(~m,1)
        np.testing.assert_allclose(g[keep].numpy(),f,atol=1e-6)
        return torch.stack([-scores[keep],scores[keep]],1).numpy()

if __name__=='__main__':
    torch.set_num_threads(2)
    for bias in [False,True]:
        torch.manual_seed(int(os.getenv('SEED',42)))
        net=LinkNet(bias)
        print('bias',bias,'active parameters',sum(p.numel() for n,p in net.named_parameters()
              if bias or not n.startswith('bias.')))
        x,g,m,y=batch(range(400))
        opt=torch.optim.AdamW(net.parameters(),lr=.003)
        for epoch in range(15):
            for idx in torch.randperm(len(x)).split(32):
                pred=net(x[idx],g[idx],m[idx])
                loss=nn.functional.cross_entropy(pred.transpose(1,2),y[idx])
                opt.zero_grad()
                loss.backward()
                opt.step()
            if epoch in [0,14]:
                print('epoch',epoch+1,'last batch loss',loss.item())
        # Keep training mode with zero dropout so fused inference paths cannot alter masks.
        with torch.no_grad():
            p=torch.randperm(24)
            ref=net(x[:2],g[:2],m[:2])[:,p]
            shifted=net(x[:2,p],g[:2,p][:,:,p],m[:2,p][:,:,p])
            torch.testing.assert_close(shifted,ref[:,:,torch.cat([p,torch.tensor([24])])],atol=1e-4,rtol=1e-4)
        ts=None
        for start,n,hard in [(10000,100,False),(20000,200,False),(30000,200,True)]:
            print('split',start)
            result=evaluate(data(start,n,hard),Adapter(net,range(start,start+n),hard),ts,
                            label='CGT' if bias else 'Transformer',only_net=True)
            if ts is None:
                ts=result
