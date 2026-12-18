from pathlib import Path
import numpy as np, torch, json, time, sys, math, csv
from torch import nn
from torch.nn import functional as F
from copy import deepcopy
root=Path(__file__).resolve().parent
torch.set_num_threads(2)
torch.set_num_interop_threads(1)
def data(prefix):
    d=root.parent/'data/mnist/MNIST/raw'
    x=np.fromfile(d/f'{prefix}-images-idx3-ubyte',offset=16,dtype=np.uint8)
    y=np.fromfile(d/f'{prefix}-labels-idx1-ubyte',offset=8,dtype=np.uint8)
    assert x.size==784*y.size
    return torch.from_numpy(x.reshape(-1,784)).float(),torch.from_numpy(y).long()
def make(conf):
    m=[]
    if conf.get('firstdrop',0):m.append(nn.Dropout(conf['firstdrop']))
    k=784
    for j,size in enumerate(conf['widths']):
        m.append(nn.Linear(k,size))
        norm=conf['norm']
        if norm=='layer':m.append(nn.LayerNorm(size))
        if norm=='batch':m.append(nn.BatchNorm1d(size))
        m.append(nn.ReLU())
        if conf['p']:m.append(nn.Dropout(conf['p']))
        k=size
    m.append(nn.Linear(k,10))
    return nn.Sequential(*m)
@torch.inference_mode()
def measure(model,x,y):
    model.eval()
    z=torch.cat([model(b) for b in x.split(1024)])
    return F.cross_entropy(z,y).item(),int((z.argmax(1)==y).sum()),z
def fit(conf,x,y,tx,ty):
    store=root/conf['name'];store.mkdir(exist_ok=False)
    torch.manual_seed(42)
    model=make(conf)
    print(conf, flush=True)
    optimizer=torch.optim.AdamW(model.parameters(),lr=conf['lr'],weight_decay=conf.get("wd",.01))
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,conf['epochs'],eta_min=conf['lr']*.02)
    with torch.no_grad():
        w0=next(m for m in model if isinstance(m,nn.Linear)).weight
        yy,xx=torch.meshgrid(torch.arange(28,dtype=torch.float),torch.arange(28,dtype=torch.float),indexing="ij")
        coords=torch.stack((xx,yy)).reshape(2,1,784)
        centers=torch.rand(2,len(w0),1,generator=torch.Generator().manual_seed(42))*22+2.5
        r2=(coords-centers).square().sum(dim=0)
        decay=conf.get("local",0)*(r2/(12.0**2)).square()
        shrink=(1-decay*conf['lr']).clamp(min=.05)
    r=torch.Generator().manual_seed(42)
    idx=torch.randperm(60000,generator=torch.Generator().manual_seed(42))
    train=idx[:54000];val=idx[54000:]; vx=x[val];vy=y[val]
    b=conf['bs'];best=math.inf;history=[]; start=time.monotonic()
    for ep in range(1,conf['epochs']+1):
        model.train();s=0.;correct=0;cur=optimizer.param_groups[0]['lr']
        for ii in train[torch.randperm(54000,generator=r)].split(b):
            z=model(x[ii]);loss=F.cross_entropy(z,y[ii])
            optimizer.zero_grad(set_to_none=True);loss.backward();optimizer.step()
            with torch.no_grad():
                if conf.get('local',0):w0.mul_(shrink)
                if conf.get('smooth',0):
                    q=w0.view(-1,1,28,28)
                    q.lerp_(F.avg_pool2d(q,3,stride=1,padding=1,count_include_pad=False),conf['smooth']*cur/conf['lr'])
            s+=len(ii)*loss.item()
            correct+=int((z.detach().argmax(1)==y[ii]).sum())
        sched.step()
        vl,vc,_=measure(model,vx,vy)
        history.append(dict(epoch=ep,lr=cur,updates=math.ceil(len(train)/b)*ep,train_loss=s/54000,train_correct=correct,val_loss=vl,val_correct=vc))
        if vl<best:
            best=vl;weights=deepcopy(model.state_dict());selected=ep
        print(conf['name'],ep,round(vl,5),vc,round(time.monotonic()-start,1),flush=True)
    model.load_state_dict(weights)
    tl,tc,zz=measure(model,tx,ty)
    torch.save(weights,store/'weights.pt')
    out=dict(params=conf,seed=42,train_size=54000,val_size=6000,mnist_size=10000,epochs=history,selected=selected,test_correct=tc,test_loss=tl,pytorch=torch.__version__)
    (store/'metrics.json').write_text(json.dumps(out,indent=2))
    print('Selected',selected,'test',tc,flush=True)
if __name__=='__main__':
    confs=[dict(name='layer',widths=[384,192],norm='layer',p=.25,lr=.002,epochs=24,bs=256),dict(name='plain',widths=[128,64],norm='none',p=0,lr=.001,epochs=20,bs=128),dict(name='deep',widths=[512,256,128],norm='layer',p=.26,lr=.002,epochs=30,bs=256)]
    x,y=data('train');tx,ty=data('t10k')
    for i in sys.argv[1:]:
        fit(confs[int(i)] if i.isdigit() else json.loads(i),x,y,tx,ty)
