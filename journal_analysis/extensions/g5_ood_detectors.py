"""Compute-matched out-of-distribution scores read from the same five-member forward
pass: epistemic uncertainty, predictive entropy, 1 - max probability, energy score,
maximum logit and member disagreement.
"""
import argparse, json
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F, timm
from scipy.stats import rankdata

EPS=1e-12
CORE5=["gnoise","blur","occlude","bright","pixelate"]; SEV=[1,2,3,4,5]
BB="vit_base_patch14_dinov2.lvd142m"
torch.backends.cudnn.enabled=False

def ent(p): return -np.sum(np.clip(p,EPS,1)*np.log(np.clip(p,EPS,1)),axis=-1)
def auroc(s,l):
    l=np.asarray(l); pos=l==1; n1,n0=int(pos.sum()),int((~pos).sum())
    if n1==0 or n0==0: return float("nan")
    r=rankdata(s); return float((r[pos].sum()-n1*(n1+1)/2)/(n1*n0))

def build(cp,dev):
    try: m=timm.create_model(BB,pretrained=False,num_classes=8,img_size=224)
    except TypeError: m=timm.create_model(BB,pretrained=False,num_classes=8)
    sd=torch.load(cp,map_location="cpu"); sd=sd.get("state_dict",sd)
    m.load_state_dict(sd,strict=True); return m.to(dev).eval()

def corrupt(x,c,s,dev,gen):
    if c=="none" or s==0: return x
    if c=="gnoise":
        std=[0,0.04,0.08,0.12,0.18,0.26][s]
        return (x+torch.randn(x.shape,generator=gen,device=dev)*std).clamp(0,1)
    if c=="blur":
        sig=[0,0.5,1.0,1.5,2.5,4.0][s]; r=max(1,int(3*sig))
        t=torch.arange(-r,r+1,dtype=torch.float32,device=dev)
        k=torch.exp(-(t**2)/(2*sig**2)); k=k/k.sum(); L=len(k); C=x.shape[1]
        wh=k.view(1,1,1,L).repeat(C,1,1,1); wv=k.view(1,1,L,1).repeat(C,1,1,1)
        y=F.conv2d(F.pad(x,(r,r,0,0),mode="reflect"),wh,groups=C)
        return F.conv2d(F.pad(y,(0,0,r,r),mode="reflect"),wv,groups=C)
    if c=="occlude":
        f=[0,0.1,0.2,0.3,0.45,0.6][s]; H=x.shape[-1]; h=int(H*f)
        y=x.clone(); o=(H-h)//2; y[:,:,o:o+h,o:o+h]=0.5; return y
    if c=="bright":
        d=[0,0.1,0.2,0.35,0.5,0.7][s]; return (x+d).clamp(0,1)
    if c=="pixelate":
        f=[0,0.9,0.75,0.6,0.45,0.3][s]; H=x.shape[-1]; n=max(4,int(H*f))
        y=F.interpolate(x,size=(n,n),mode="area")
        return F.interpolate(y,size=(H,H),mode="nearest")
    raise ValueError(c)

def infer(models,pixels,idx,c,s,dev,bs=128):
    mean=torch.tensor([0.485,0.456,0.406]).view(1,3,1,1).to(dev)
    std=torch.tensor([0.229,0.224,0.225]).view(1,3,1,1).to(dev)
    gen=torch.Generator(device=dev); gen.manual_seed(1234)
    n=len(idx); K=len(models)
    logits=np.zeros((K,n,8),dtype=np.float64)
    with torch.no_grad():
        for k,m in enumerate(models):
            for a in range(0,n,bs):
                bi=idx[a:a+bs]
                raw=torch.from_numpy(pixels[bi].astype(np.float32)/255.0).to(dev)
                x=raw.unsqueeze(1)
                x=F.interpolate(x,size=(224,224),mode="bilinear",align_corners=False)
                x=corrupt(x.repeat(1,3,1,1),c,s,dev,gen)
                logits[k,a:a+bs]=m((x-mean)/std).float().cpu().numpy()
    return logits

def scores(logits):
    probs=torch.softmax(torch.from_numpy(logits),dim=-1).numpy()
    mp=probs.mean(0); ml=logits.mean(0)
    tot=ent(mp); ale=np.stack([ent(probs[k]) for k in range(len(probs))]).mean(0)
    epi=np.maximum(tot-ale,0.0)
    lse=torch.logsumexp(torch.from_numpy(ml),dim=-1).numpy()
    return {"epistemic (ours)":epi,"predictive entropy":tot,"1 - maxprob":1-mp.max(1),
            "energy":-lse,"max-logit":-ml.max(1),
            "member disagreement (std maxprob)":probs.max(2).std(0)}

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--ckpt-glob",default="data/ckpt_dino_s{}/vit_ft_best.pt")
    ap.add_argument("--seeds",default="42,43,44,45,46")
    ap.add_argument("--out",default="data/analysis_shift/g5_ood_detectors.json")
    ap.add_argument("--device",default="cuda:0")
    a=ap.parse_args()
    dev=torch.device(a.device)
    models=[build(a.ckpt_glob.format(s),dev) for s in a.seeds.split(",")]
    meta=np.load("data/processed/ferplus_test.npz",allow_pickle=True)
    idx=meta["row_index"]; pixels=np.load("data/raw/fer2013_pixels.npy")
    clean=scores(infer(models,pixels,idx,"none",0,dev))
    np.savez_compressed("data/analysis_shift/g5_scores_clean.npz", **clean)
    per={k:[] for k in clean}
    ood_store={k:[] for k in clean}
    for c in CORE5:
        for s in SEV:
            o=scores(infer(models,pixels,idx,c,s,dev))
            for k in clean:
                lab=np.concatenate([np.zeros(len(idx),int),np.ones(len(idx),int)])
                per[k].append(auroc(np.concatenate([clean[k],o[k]]),lab))
                ood_store[k].append(o[k])
            print(f"{c}_s{s} done",flush=True)
    np.savez_compressed("data/analysis_shift/g5_scores_ood.npz",
                        **{k:np.concatenate(v) for k,v in ood_store.items()})
    out={"note":"all detectors read off the same 5-member forward pass; compute is identical",
         "shift AUROC, mean over 25 corruption x severity cells":
             {k:round(float(np.mean(v)),4) for k,v in per.items()}}
    Path(a.out).parent.mkdir(parents=True,exist_ok=True)
    json.dump(out,open(a.out,"w"),indent=2,ensure_ascii=False)
    print(json.dumps(out,indent=2,ensure_ascii=False))

if __name__=="__main__": raise SystemExit(main())
