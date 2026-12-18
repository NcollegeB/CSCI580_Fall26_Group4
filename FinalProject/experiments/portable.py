from check import *
from torch.export import Dim
src,ck=load('mix')
mdl=nn.Sequential(nn.Flatten(),*list(src.children())).eval()
folder=root/'export';folder.mkdir(exist_ok=True)
torch.save(mdl.state_dict(),folder/'Group4-MLP-weights.pt')
ex=torch.export.export(mdl,(images[:4].contiguous(),),dynamic_shapes=({0:Dim('batch',min=1,max=10000)},))
torch.export.save(ex,folder/'Group4-MLP.pt2')
reload=torch.export.load(folder/'Group4-MLP.pt2').module()
with torch.inference_mode():
    for imgs,truth,n in ((images,labels,241),(test.reshape(-1,1,28,28),ty,9898)):
        values=torch.cat([reload(b) for b in imgs.split(64)])
        assert torch.equal(values.argmax(1),mdl(imgs).argmax(1))
        assert int((values.argmax(1)==truth).sum())==n
        assert torch.equal(values[:1].argmax(1),reload(imgs[:1]).argmax(1))
        print('Verified loaded model on',n,'/',len(imgs))
    assert torch.equal(reload(images).argmax(1),mdl(images).argmax(1))
    (folder/'layout.txt').write_text(str(mdl))
