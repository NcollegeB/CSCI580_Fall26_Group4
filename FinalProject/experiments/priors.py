from prior import *
x,y=data('train');tx,ty=data('t10k')
x.div_(255).sub_(0.5).div_(0.5)
tx.div_(255).sub_(0.5).div_(0.5)
entries=[
 dict(name='localL2',widths=[384,192],norm='batch',p=.32,lr=.002,epochs=28,bs=256,local=6.0),
 dict(name='smooth',widths=[384,192],norm='batch',p=.32,lr=.002,epochs=28,bs=256,smooth=.022),
 dict(name='mix',widths=[512,256,128],norm='batch',p=.30,lr=.0025,epochs=30,bs=256,local=9.0,smooth=.007)]
for i in sys.argv[1:]:
    fit(entries[int(i)],x,y,tx,ty)
