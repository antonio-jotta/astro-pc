"""Paired confidence and static corruption readouts of the new one-epoch classifiers."""
import argparse
import csv
import json
import hashlib
import math
import statistics
import sys
from pathlib import Path
import torch
from torch.nn import functional as F

from replay import HERE, REF
sys.path.insert(0,str(HERE.parent))
from paired_analysis import write, paired_stats, holm

DOMAINS=("clean","gaussian_noise","motion_blur","brightness","pixelation")


def stats(logits,y):
    logp=logits.double().log_softmax(1)
    py=logp.gather(1,y[:,None]).squeeze(1)
    p=logp.exp()
    top, pred=p.max(1)
    competitor=logits.masked_fill(F.one_hot(y,10).bool(),float("-inf")).max(1).values
    return dict(ce=-py,accuracy_pp=100.*(pred==y).double(),p_true=py.exp(),p_top=top,
                true_margin=logits.gather(1,y[:,None]).squeeze(1)-competitor,
                logit_norm_centered=torch.linalg.vector_norm(logits-logits.mean(1,keepdim=True),dim=1))


def eval_logits(model,x):
    with torch.no_grad():
        return torch.cat([model(xx) for xx in x.split(256)])


def own_attack(model,x,y,eps):
    adversarial=[]
    for xx,yy in zip(x.split(256),y.split(256)):
        xx=xx.detach().requires_grad_(True)
        g,=torch.autograd.grad(F.cross_entropy(model(xx),yy),xx)
        adversarial.append((xx.detach()+eps/.3081*g.sign()).clamp(-.1307/.3081,(1-.1307)/.3081))
    return torch.cat(adversarial)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream",type=Path,required=True)
    parser.add_argument("--weights",type=Path,required=True)
    parser.add_argument("--mnist-gz",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    src=args.upstream.resolve()
    hashes=json.loads((HERE/"upstream_sha256.json").read_text())
    for name,h in hashes.items():
        if hashlib.sha256((src/name).read_bytes()).hexdigest()!=h:
            raise ValueError("Upstream hash differs: "+name)
    sys.path.insert(0,str(src))
    from exp_static_corruptions import apply_corruption
    from model import MLP
    sys.path.insert(0,str(HERE.parent.parent/'training'))
    from run_mnist import read_idx
    images=read_idx(args.mnist_gz,'t10k-images-idx3-ubyte.gz',False)
    y=torch.tensor(read_idx(args.mnist_gz,'t10k-labels-idx1-ubyte.gz',False),dtype=torch.long)
    torch.set_num_threads(1)
    x=torch.tensor(images,dtype=torch.float32).unsqueeze(1)/255.
    # Run the exact reference corruption functions on raw [0,1] images, then normalize.
    domains={}
    for c in DOMAINS:
        u=torch.stack([apply_corruption(v,corruption=c,idx=i,noise_seed=12345,gaussian_std=.275,
                       brightness_delta=.25,motion_kernel=11,pixel_size=5) for i,v in enumerate(x)])
        domains[c]=((u-.1307)/.3081).flatten(1)
    all_scores=[]; strata=[]; audit=[]
    for seed in range(5):
        models={}
        own_logits={}
        for method in ("PC","Astro-PC"):
            path=args.weights/f"{method}-seed{seed}.pt"
            archive=torch.load(path,weights_only=True,map_location="cpu")
            if (archive["upstream_commit"],archive["seed"],archive["method"],archive["epochs"])!=(REF,seed,method,1):
                raise ValueError(f"Unexpected checkpoint metadata: {path}")
            model=MLP(784,tuple(archive['hidden_widths']),10,archive["activation"])
            model.load_state_dict(archive["state_dict"]); model.eval()
            models[method]=model
            for param in model.parameters():
                param.requires_grad_(False)
            zeros=[int((lay.weight==0).sum()) for lay in model.layers]
            audit.append(dict(seed=seed,model=method,sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                              zero_effective_weights=sum(zeros),per_layer="|".join(map(str,zeros))))
        attacks={k:own_attack(model,domains['clean'],y,.05) for k,model in models.items()}
        for method,model in models.items():
            other="PC" if method=="Astro-PC" else "Astro-PC"
            datasets=dict(domains,fgsm_own=attacks[method],fgsm_transfer=attacks[other])
            for c,xx in datasets.items():
                logits=eval_logits(model,xx)
                sc=stats(logits,y)
                if not all(torch.isfinite(val).all() for val in sc.values()):
                    raise FloatingPointError("Nonfinite logit readout")
                correct=sc["accuracy_pp"]>0
                rec=dict(seed=seed,model=method,condition=c,n=len(y),
                         **{k:float(v.double().mean()) for k,v in sc.items()})
                rec['p_top_when_wrong']=float(sc['p_top'][~correct].mean())
                rec['p_top_when_correct']=float(sc['p_top'][correct].mean())
                all_scores.append(rec)
                if c=="fgsm_own":
                    own_logits[method]=sc
        pc_ok=own_logits['PC']['accuracy_pp']>0
        astro_ok=own_logits['Astro-PC']['accuracy_pp']>0
        for label,selected in (("both_correct",pc_ok&astro_ok),("both_wrong",~pc_ok&~astro_ok),
                               ("PC_wrong_Astro_correct",~pc_ok&astro_ok),("PC_correct_Astro_wrong",pc_ok&~astro_ok)):
            n=int(selected.sum())
            delta=own_logits['Astro-PC']['ce']-own_logits['PC']['ce']
            strata.append(dict(seed=seed,stratum=label,n_images=n,
                              ce_difference_on_stratum=float(delta[selected].mean()) if n else None,
                              contribution_to_overall_ce_difference=float(delta[selected].sum())/len(y)))
        print(f"Completed saved checkpoint pair {seed}",flush=True)
    write(args.out/'scores.csv',all_scores); write(args.out/'attack_strata.csv',strata); write(args.out/'effective_weights.csv',audit)
    metrics=["ce","accuracy_pp","p_true","p_top","true_margin","logit_norm_centered","p_top_when_wrong","p_top_when_correct"]
    report=[]
    for c in (*DOMAINS,"fgsm_own","fgsm_transfer","three_nonpixel_corruptions","four_corruptions"):
        wanted=(("gaussian_noise","motion_blur","brightness") if c=="three_nonpixel_corruptions"
                else DOMAINS[1:] if c=="four_corruptions" else (c,))
        for metric in metrics:
            by_model={}
            for m in ("PC","Astro-PC"):
                by_model[m]=[statistics.mean(row[metric] for row in all_scores
                    if (row['seed'],row['model'])==(s,m) and row['condition'] in wanted) for s in range(5)]
            A,B=by_model['Astro-PC'],by_model['PC']
            result=paired_stats([a-b for a,b in zip(A,B)],None)
            report.append(dict(condition=c,metric=metric,pc_mean=statistics.mean(B),full_mean=statistics.mean(A),**result))
    for r,p in zip(report,holm([r['p_sign_flip'] for r in report])):
        r['p_sign_flip_holm_all_readouts']=p
    write(args.out/'summary.csv',report)
    (args.out/'protocol.json').write_text(json.dumps(dict(torch=torch.__version__,upstream=REF,epsilon=.05,
           seeds=list(range(5)),test_images=len(y),corruptions=list(DOMAINS),context_cues=False),indent=2))


if __name__=="__main__":
    main()
