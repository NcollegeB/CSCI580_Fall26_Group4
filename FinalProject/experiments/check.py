from trial import *
from PIL import Image, ImageOps
from torchvision import transforms
from hashlib import sha256
import importlib
project=root.parent
sourcefile=project/'Classifier.ipynb'
notebook=json.loads(sourcefile.read_bytes())
def source(i):return ''.join(notebook['cells'][i]['source'])
digits_dir=project/'digits'
exec(source(3).split('# datasets')[0])
exec(source(14).split('class_rows =')[0])
images=torch.stack([prepare_class_image(f) for f in class_paths])
assert len(images)==300 and images.shape==(300,1,28,28)
labels=torch.tensor([int(f.stem.split('-')[0]) for f in class_paths])
g=torch.tensor([int(f.stem.split('-')[1]) for f in class_paths])
tx,ty=data('t10k')
test=(tx/255.0-0.5)/0.5
for i in [0,3,41,777,5000,9999]:
    assert torch.equal(image_transform(Image.fromarray(tx[i].reshape(28,28).byte().numpy())).flatten(),test[i])
x,y=data('train')
valid=torch.randperm(60000,generator=torch.Generator().manual_seed(42))[54000:]
vx=(x[valid]/255.0-0.5)/0.5;vy=y[valid];del x,y
def load(name):
    if name=='baseline':
        m=nn.Sequential(nn.Flatten(),nn.Linear(784,128),nn.ReLU(),nn.Linear(128,64),nn.ReLU(),nn.Linear(64,10))
        ck=root.parent/'verify16/extended-10-epochs/mnist-mlp-lr-0.001-budget-10.pt'
    elif name=='normA':
        sys.path.insert(0,str(root.parent/'raw75_alt'))
        m=importlib.import_module('train_normalized_A').make_model()
        ck=root.parent/'raw75_alt/normalized-A/mnist_normalized_mlp_A.pt'
    else:
        folder=root/name;config=json.loads((folder/'metrics.json').read_text())
        m=make(config['params']);ck=folder/'weights.pt'
    m.load_state_dict(torch.load(ck,map_location='cpu',weights_only=True),strict=True);m.eval()
    return m,ck
def evaluate(name):
    dest=root/name;dest.mkdir(exist_ok=True)
    model,ck=load(name)
    vl,vc,_=measure(model,vx,vy)
    tl,tc,tz=measure(model,test,ty)
    with torch.no_grad():
        z=torch.cat([model(img.reshape(1,784)) for img in images]);yp=z.argmax(dim=1)
        assert torch.equal(yp,model(images.flatten(1)).argmax(1))
    hits=yp==labels; n=int(hits.sum())
    if name=='baseline':
        assert (n,tc)==(209,9731)
        rows=list(csv.DictReader((root.parent/'verify16/extended-10-epochs/evaluation/class-predictions.csv').open()))
        assert all((int(a['predicted']),a['path'])==(int(pred),p.relative_to(digits_dir).as_posix()) for a,pred,p in zip(rows,yp,class_paths))
    result=dict(name=name,n_params=sum(t.numel() for t in model.parameters()),val_loss=vl,val_correct=vc,mnist_test_loss=tl,mnist_correct=tc,class_correct=n,class_count=300,by_group=[int(hits[g==k].sum()) for k in range(1,12)],by_digit=[int(hits[labels==k].sum()) for k in range(10)],normalized_input_sha256=sha256(images.numpy().tobytes()).hexdigest(),weight_sha256=sha256(ck.read_bytes()).hexdigest(),notebook_sha256=sha256(sourcefile.read_bytes()).hexdigest())
    (dest/'eval.json').write_text(json.dumps(result,indent=2))
    with (dest/'class-predictions.csv').open('w',newline='') as f:
        cw=csv.writer(f);cw.writerow(['path','actual','prediction','correct'])
        for path,actual,pred in zip(class_paths,labels,yp):cw.writerow([path.relative_to(digits_dir).as_posix(),int(actual),int(pred),int(actual==pred)])
    with (dest/'mnist-predictions.csv').open('w',newline='') as f:
        cw=csv.writer(f);cw.writerow(['actual','predicted']);cw.writerows(zip(ty.tolist(),tz.argmax(1).tolist()))
    print(name,round(vl,5),vc,tc,n,round(n/3,2),result['by_group'],flush=True)
if __name__=='__main__':
    for nm in sys.argv[1:]:evaluate(nm)
