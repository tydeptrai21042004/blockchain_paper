"""Official MNIST and Fashion-MNIST IDX files, trained LeNet and exact integer export."""
from __future__ import annotations
import gzip, hashlib, json, math, struct, urllib.request
from pathlib import Path
import numpy as np

FILES=['train-images-idx3-ubyte.gz','train-labels-idx1-ubyte.gz','t10k-images-idx3-ubyte.gz','t10k-labels-idx1-ubyte.gz']
SOURCES={
 'mnist': {'base':'https://ossci-datasets.s3.amazonaws.com/mnist/', 'md5':['f68b3c2dcbeaaa9fbdd348bbdeb94873','d53e105ee54ea40749a09fcbcd1e9432','9fb629c4189551a2d022fa330f9573f3','ec29112dd5afa0611ce80d1b7f02629c'], 'homepage':'https://yann.lecun.com/exdb/mnist/', 'paper':'https://doi.org/10.1109/5.726791'},
 'fashion_mnist': {'base':'https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/', 'md5':['8d4fb7e6c68d591d4c3dfef9ec88bf0d','25c81989df183df01b3e8a0aad5dffbe','bef4ecab320f06d8554ea6380940ec79','bb300cfdad3c16e7a12a480ee83cd310'], 'homepage':'https://github.com/zalandoresearch/fashion-mnist','paper':'https://doi.org/10.48550/arXiv.1708.07747'}}
SCALE=128

def load_idx(path):
    data=gzip.decompress(path.read_bytes());magic,n=struct.unpack('>II',data[:8])
    if magic==2051:
        h,w=struct.unpack('>II',data[8:16]);assert (h,w)==(28,28)
        return np.frombuffer(data[16:],dtype=np.uint8).reshape(n,h,w).copy()
    if magic==2049:return np.frombuffer(data[8:],dtype=np.uint8).reshape(n).copy()
    raise ValueError('invalid IDX magic')

def dataset(name,cache):
    spec=SOURCES[name];cache=Path(cache)/name;cache.mkdir(parents=True,exist_ok=True); arrays=[]; meta=[]
    for filename,expected in zip(FILES,spec['md5']):
        path=cache/filename;url=spec['base']+filename
        if not path.exists():
            tmp=path.with_suffix('.part')
            with urllib.request.urlopen(url,timeout=120) as response, tmp.open('wb') as f:f.write(response.read())
            tmp.replace(path)
        raw=path.read_bytes()
        if hashlib.md5(raw).hexdigest()!=expected:raise ValueError(f'Dataset checksum mismatch: {path}; delete and retry')
        arrays.append(load_idx(path));meta.append({'file':filename,'url':url,'md5':expected,'sha256':hashlib.sha256(raw).hexdigest()})
    assert [len(x) for x in arrays]==[60000,60000,10000,10000]
    return arrays,meta

def quantize_layers(layers):
    result=[]
    for layer in layers:
        w=layer.weight.detach().cpu().numpy();b=layer.bias.detach().cpu().numpy()
        peak=float(np.abs(w).max());shift=max(0,min(20,math.floor(math.log2(127/max(peak,1e-12)))))
        q=np.rint(w*(2**shift));qb=np.rint(b*SCALE*(2**shift))
        if np.max(np.abs(q))>127 or np.max(np.abs(qb))>2147483647:raise ValueError('quantization overflow')
        result.append({'weight':q.astype(np.int8).reshape(-1).tolist(),'bias':qb.astype(np.int32).tolist(),'shift':shift,'shape':list(w.shape)})
    return result

def integer_batch(x,params):
    """Integer-valued float64 tensor ops; all accumulations are bounded far below 2**53."""
    import torch
    import torch.nn.functional as F
    x=x.to(torch.float64)
    for i,p in enumerate(params):
        w=torch.tensor(p['weight'],dtype=torch.float64).reshape(p['shape']);b=torch.tensor(p['bias'],dtype=torch.float64)
        x=F.conv2d(x,w,b) if i<2 else F.linear(x.flatten(1),w,b)
        x=torch.floor(x/(2**p['shift'])).clamp(-32768,32767)
        if i<4:x=x.relu()
        if i<2:x=F.max_pool2d(x,2)
    return x

def prepare(name,cache,out,epochs=3,samples=10,seed=42):
    import torch
    from torch import nn
    import torch.nn.functional as F
    torch.manual_seed(seed);torch.use_deterministic_algorithms(True);torch.set_num_threads(min(4,torch.get_num_threads()))
    (train_x,train_y,test_x,test_y),files=dataset(name,cache)
    def inputs(a):return F.pad(torch.from_numpy(a).unsqueeze(1).float()/255,(2,2,2,2))
    x=inputs(train_x);y=torch.from_numpy(train_y).long();xt=inputs(test_x);yt=torch.from_numpy(test_y).long()
    model=nn.Sequential(nn.Conv2d(1,6,5),nn.ReLU(),nn.MaxPool2d(2),nn.Conv2d(6,16,5),nn.ReLU(),nn.MaxPool2d(2),nn.Flatten(),nn.Linear(400,120),nn.ReLU(),nn.Linear(120,84),nn.ReLU(),nn.Linear(84,10))
    optimizer=torch.optim.Adam(model.parameters(),lr=.001);gen=torch.Generator().manual_seed(seed)
    for epoch in range(epochs):
        model.train();loss_sum=0.
        for ids in torch.randperm(len(x),generator=gen).split(128):
            optimizer.zero_grad();loss=F.cross_entropy(model(x[ids]),y[ids]);loss.backward();optimizer.step();loss_sum+=float(loss.detach())*len(ids)
        print(name,'epoch',epoch+1,'loss',loss_sum/len(x),flush=True)
    model.eval();params=quantize_layers([m for m in model if isinstance(m,(nn.Conv2d,nn.Linear))]);qi=torch.round(xt*SCALE).to(torch.int32)
    with torch.no_grad():
        fp=torch.cat([model(a).argmax(1) for a in xt.split(128)])
        ip=torch.cat([integer_batch(a,params).argmax(1) for a in qi.split(128)])
    out=Path(out)/name;out.mkdir(parents=True,exist_ok=True)
    (out/'quantized_model.json').write_text(json.dumps(params));torch.save(model.state_dict(),out/'model.pt')
    if not 1<=samples<=len(xt):raise ValueError('invalid sample count')
    groups=[np.flatnonzero(test_y==label).tolist() for label in range(10)]
    # Fixed class-balanced order: first example of each class, then second, etc.
    indices=[g[r] for r in range(max(map(len,groups))) for g in groups if r<len(g)][:samples]
    metadata={'dataset':name,'source':SOURCES[name],'files':files,'seed':seed,'epochs':epochs,'train_size':len(x),'test_size':len(xt),'float_test_accuracy':float((fp==yt).float().mean()),'integer_test_accuracy':float((ip==yt).float().mean()),'sample_indices':indices,'sample_selection':'round-robin across labels, ascending official test index within each label','scale':SCALE,'torch':torch.__version__,'weight_sha256':hashlib.sha256((out/'quantized_model.json').read_bytes()).hexdigest()}
    (out/'metadata.json').write_text(json.dumps(metadata,indent=2));print(name,metadata['float_test_accuracy'],metadata['integer_test_accuracy'],flush=True)
    for index in indices:
        data={'index':index,'label':int(yt[index]),'integer_prediction':int(ip[index]),'input':qi[index].flatten().tolist()}
        (out/f'sample_{index}.json').write_text(json.dumps(data))
    return out
