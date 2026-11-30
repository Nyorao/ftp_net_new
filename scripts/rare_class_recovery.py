"""Prompt intervention diagnostics and bounded, labeled-only LF calibration.

GT prompts are permitted ONLY in the explicitly named oracle diagnostic.
Calibration consumes the original first 1492 training slices and Qwen prompts.
"""
import argparse
from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
import random
import time
import shutil

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from scipy.ndimage import zoom
from torch.utils.data import DataLoader

from config import load_cfg_from_cfg_file
from dataset.dataset_frequency_text import Spider_dataset
from model.model_ftp import CPS
from preprocess.qwen3_8_flash_single_sample import FULL_TEMPLATE
from preprocess.gen_text2 import generate_dynamic_text
from utils.utils import DiceLoss
from utils.rare_anatomical_order import restore_terminal_labels, restore_with_disc_anchor

NEUTRAL = 'An MR image of a spine. Detailed anatomical description is unavailable.'


def plain(t):
    return t.as_tensor() if hasattr(t, 'as_tensor') else t


def make_dataset(cfg, split):
    # Instantiate validation transforms even for labeled-train calibration:
    # full-field, resize-only, no rare-target loss and no unlabeled GT scan.
    ds = Spider_dataset(image_path=cfg.root_path, mode='valid', image_size=cfg.image_size,
        num_classes=cfg.num_classes, tokenizer=cfg.bert_type, text_length=cfg.text_length,
        text_subdir='qwen_text', strict_text=True)
    if split != 'valid':
        root = Path(cfg.root_path)/split
        for attr, folder in [('image_path','image'),('lf_path','low_frequency'),
                             ('hf_path','high_frequency'),('mask_path','label'),('text_path','qwen_text')]:
            setattr(ds, attr, str(root/folder))
        ds.image_list = sorted(p.name for p in (root/'image').glob('*.png'))
    if split == 'train': ds.image_list = ds.image_list[:cfg.labelnum]
    return ds


def texts(batch):
    t = batch['text']
    return ({k:plain(t[k]).cuda() for k in ('input_ids','attention_mask')},
            {k:plain(t[k+'2']).cuda() for k in ('input_ids','attention_mask')})


def tokenize(ds, strings):
    t = ds.tokenizer(strings, padding='max_length', truncation=True,
                     max_length=ds.text_length, return_tensors='pt')
    return {k:t[k].cuda() for k in ('input_ids','attention_mask')}


class Counts:
    def __init__(self):
        self.cm = np.zeros((20,20),dtype=np.int64)
        self.rows = []

    def add(self, logits, target, name):
        prediction = logits.argmax(1)[0].cpu().numpy()
        self.add_map(prediction,target,name)

    def add_map(self, prediction, target, name):
        target = plain(target)[0,0].cpu().numpy().astype(np.int64)
        if prediction.shape != target.shape:
            prediction = zoom(prediction, tuple(a/b for a,b in zip(target.shape,prediction.shape)), order=0)
        cm = np.bincount((target*20+prediction).ravel(),minlength=400).reshape(20,20)
        self.cm += cm
        tp, gt, pred = cm.diagonal(),cm.sum(1),cm.sum(0)
        dice = [float(2*tp[c]/(gt[c]+pred[c])) if gt[c] else None for c in range(1,20)]
        self.rows.append(dict(sample=name, dice=dice,
            rare={str(c):dict(tp=int(tp[c]),gt=int(gt[c]),pred=int(pred[c])) for c in (9,19)}))

    def report(self):
        tp, gt, pred = self.cm.diagonal(),self.cm.sum(1),self.cm.sum(0)
        cls = {}
        for c in range(1,20):
            ds = [r['dice'][c-1] for r in self.rows if r['dice'][c-1] is not None]
            cls[str(c)] = dict(dice=float(np.mean(ds)) if ds else None,
                pooled_dice=float(2*tp[c]/(gt[c]+pred[c])) if gt[c]+pred[c] else None,
                recall=float(tp[c]/gt[c]) if gt[c] else None,
                precision=float(tp[c]/pred[c]) if pred[c] else None,
                tp=int(tp[c]),gt=int(gt[c]),pred=int(pred[c]),fp=int(pred[c]-tp[c]))
        means = [np.mean([d for d in r['dice'] if d is not None]) for r in self.rows
                 if any(d is not None for d in r['dice'])]
        return dict(samples=len(self.rows),mean_dice=float(np.mean(means)),classes=cls,
                    confusion=self.cm.tolist(),per_sample=self.rows)


@torch.no_grad()
def evaluate(model, ds, modes=('qwen',), with_hf=False, topology=False, topology_disc=False,
             prediction_dir=None):
    model.eval()
    meters={m:Counts() for m in modes}
    meters['visual']=Counts()
    if with_hf: meters['hf']=Counts()
    if topology: meters['qwen_order']=Counts()
    topology_decisions=[]
    for i,b in enumerate(DataLoader(ds,batch_size=1,num_workers=2,shuffle=False)):
        t1,t2=texts(b)
        x=torch.cat([plain(b['image']),plain(b['lf'])],1).cuda()
        for j,mode in enumerate(modes):
            if mode=='qwen': prompt=t2
            elif mode=='full': prompt=tokenize(ds,[FULL_TEMPLATE])
            elif mode=='neutral': prompt=tokenize(ds,[NEUTRAL])
            elif mode=='gt_oracle':
                name=Path(b['file_name'][0]).with_suffix('.txt').name
                prompt=tokenize(ds,[(Path(ds.text_path).parent/'text'/name).read_text()])
            elif mode=='gt_matched':
                # Diagnostic intervention only: identical Qwen sentence template,
                # with anatomy taken from GT; never used for calibration/deployment.
                prompt=tokenize(ds,[generate_dynamic_text(plain(b['label'])[0,0].numpy())])
            else: raise ValueError(mode)
            visual,guided=model([x,t1,prompt],step=1)
            assert torch.isfinite(guided).all()
            meters[mode].add(guided,b['label'],b['file_name'][0])
            def save_prediction(pred, folder):
                if prediction_dir is None: return
                shape=b['label'].shape[-2:]
                pred=zoom(pred,tuple(a/z for a,z in zip(shape,pred.shape)),order=0)
                dest=Path(prediction_dir)/folder
                dest.mkdir(parents=True,exist_ok=True)
                Image.fromarray(np.flipud(pred.T).astype(np.uint8)).save(
                    dest/(Path(b['file_name'][0]).stem+'_pred.png'))
            if mode=='qwen': save_prediction(guided.argmax(1)[0].cpu().numpy(),'baseline')
            if topology and mode=='qwen':
                rule=restore_with_disc_anchor if topology_disc else restore_terminal_labels
                corrected,decisions=rule(guided.argmax(1)[0].cpu().numpy())
                meters['qwen_order'].add_map(corrected,b['label'],b['file_name'][0])
                if decisions: topology_decisions.append(dict(sample=b['file_name'][0],decisions=decisions))
                save_prediction(corrected,'corrected')
            if j==0: meters['visual'].add(visual,b['label'],b['file_name'][0])
        if with_hf:
            _,hf=model(torch.cat([plain(b['image']),plain(b['hf'])],1).cuda(),step=2)
            meters['hf'].add(hf,b['label'],b['file_name'][0])
        if (i+1)%100==0: print('eval',i+1,len(ds),flush=True)
    result={m:c.report() for m,c in meters.items()}
    if topology: result['qwen_order']['decisions']=topology_decisions
    return result


def choose_batch(rng, pools, total):
    chosen=[]
    for c in (9,19):
        case=rng.choice(sorted(pools[c]))
        candidates=[i for i in pools[c][case] if i not in chosen]
        if not candidates: candidates=[i for ids in pools[c].values() for i in ids if i not in chosen]
        chosen.append(rng.choice(candidates))
    chosen.extend(rng.sample([i for i in range(total) if i not in chosen],4))
    return chosen


def compact(results):
    return {m:dict(mean_dice=r['mean_dice'],rare={c:r['classes'][c] for c in ('9','19')})
            for m,r in results.items()}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode',choices=['diagnose','classifier','decoder'],required=True)
    p.add_argument('--config',default='configs/ftp_net_qwen_s2.yaml')
    p.add_argument('--checkpoint',default='save_models_qwen_s2_20260923/ftp_net_best_model.pth')
    p.add_argument('--output',required=True)
    p.add_argument('--steps',type=int,default=600)
    p.add_argument('--eval-every',type=int,default=200)
    p.add_argument('--lr',type=float,default=None)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--prompts',nargs='+',default=['qwen','gt_oracle','full','neutral'])
    p.add_argument('--diagnostic-split',choices=['valid','train','test'],default='valid')
    p.add_argument('--rare-only',action='store_true')
    p.add_argument('--topology',action='store_true')
    p.add_argument('--topology-disc',action='store_true')
    p.add_argument('--save-predictions',action='store_true')
    a=p.parse_args()
    if a.topology_disc and not a.topology: p.error('--topology-disc requires --topology')
    if a.diagnostic_split=='test' and (a.mode!='diagnose' or a.prompts!=['qwen'] or a.rare_only):
        p.error('Final test allows full-set Qwen-only evaluation; no oracle or subset selection')
    out=Path(a.output); out.mkdir(parents=True,exist_ok=False)
    source=out/'source'; source.mkdir()
    for src in [Path(__file__),Path('utils/rare_anatomical_order.py')]:
        shutil.copyfile(src,source/src.name)
    started=time.monotonic()
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    torch.backends.cudnn.deterministic=True; torch.backends.cudnn.benchmark=False
    torch.set_num_threads(1)
    cfg=load_cfg_from_cfg_file(a.config)
    model=CPS(in_chans=cfg.in_chans,num_classes=cfg.num_classes,bert_type=cfg.bert_type,
        txt_emb=torch.load(cfg.text_emb_path,map_location='cpu').cuda(),
        text_length=cfg.text_length,vision_type=cfg.vision_type).cuda()
    model.load_state_dict(torch.load(a.checkpoint,map_location='cpu'),strict=True)
    protocol=dict(**vars(a),cuda=os.environ.get('CUDA_VISIBLE_DEVICES'),
        initial_sha256=hashlib.sha256(Path(a.checkpoint).read_bytes()).hexdigest(),
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        training='original first 1492 train slices only; unchanged Qwen; resize-only full field',
        selection='valid only, rare mean pooled Dice; common mean Dice drop <= 0.02 vs initial',
        metric_grid='native label grid; scipy nearest zoom of argmax, matching test_slice',
        test_policy='one fixed final test; no tuning' if a.diagnostic_split=='test' else 'test not accessed',
        batch='6 labeled: 1 class9 case-balanced + 1 class19 case-balanced + 4 general; no duplicates',
        loss='0.4 weighted CE (rare=5, rest=1) + 0.6 original Dice; no pseudo labels',
        no_augmentation=True)
    (out/'protocol.json').write_text(json.dumps(protocol,indent=2))
    valid=make_dataset(cfg,a.diagnostic_split if a.mode=='diagnose' else 'valid')
    if a.mode=='diagnose':
        if a.rare_only:
            rows=json.loads(Path('paper_review/prompt_accuracy_20260924/samples.json').read_text())
            subset='train_labeled' if a.diagnostic_split=='train' else 'valid'
            names={r['sample'] for r in rows if r['subset']==subset and set(r['gt']) & {9,19}}
            valid.image_list=[n for n in valid.image_list if n in names]
        result=evaluate(model,valid,a.prompts,with_hf=True,topology=a.topology,
                        topology_disc=a.topology_disc,
                        prediction_dir=out/'predictions' if a.save_predictions else None)
        (out/'results.json').write_text(json.dumps(result,indent=2))
        print(json.dumps(compact(result),indent=2),flush=True)
    else:
        train=make_dataset(cfg,'train')
        rows=json.loads(Path('paper_review/prompt_accuracy_20260924/samples.json').read_text())
        rows=[r for r in rows if r['subset']=='train_labeled']
        assert [r['sample'] for r in rows]==train.image_list
        pools={c:defaultdict(list) for c in (9,19)}
        for i,r in enumerate(rows):
            for c in pools:
                if c in r['gt']: pools[c][r['case']].append(i)
        for param in model.parameters(): param.requires_grad=False
        module=model.branch1.decoder.seg_layers[-1] if a.mode=='classifier' else model.branch1.decoder
        for param in module.parameters(): param.requires_grad=True
        lr=a.lr or (1e-3 if a.mode=='classifier' else 1e-4)
        opt=torch.optim.AdamW(module.parameters(),lr=lr,weight_decay=0.01)
        dice=DiceLoss(20); weights=torch.ones(20,device='cuda'); weights[[9,19]]=5
        rng=random.Random(a.seed)
        cache={}
        def fetch(i):
            if i not in cache:
                item=train[i]
                item['label']=F.interpolate(plain(item['label']).float()[None],
                    size=(224,224),mode='nearest')[0].long()
                cache[i]=item
            return cache[i]
        from torch.utils.data._utils.collate import default_collate
        best=-1; baseline_common=None
        for step in range(a.steps+1):
            if step%a.eval_every==0 or step==a.steps:
                result=evaluate(model,valid)
                (out/f'valid_step_{step:04d}.json').write_text(json.dumps(result,indent=2))
                r=result['qwen']
                common=float(np.mean([v['dice'] for c,v in r['classes'].items()
                                      if c not in ('9','19') and v['dice'] is not None]))
                rare=np.mean([r['classes'][c]['pooled_dice'] for c in ('9','19')])
                if baseline_common is None: baseline_common=common
                acceptable=common >= baseline_common-0.02
                if acceptable and rare>best:
                    best=rare
                    torch.save(model.state_dict(),out/'best_model.pth')
                    (out/'selection.json').write_text(json.dumps(dict(step=step,rare_mean_pooled_dice=rare,
                        common_mean_dice=common,baseline_common_mean_dice=baseline_common),indent=2))
                print('VALID',step,json.dumps(compact(result)),'acceptable',acceptable,flush=True)
            if step==a.steps: break
            # eval mode disables dropout/stochastic depth in frozen representation;
            # gradients still update the selected decoder/classifier parameters.
            model.eval()
            indices=choose_batch(rng,pools,len(train))
            b=default_collate([fetch(i) for i in indices])
            t1,t2=texts(b)
            x=torch.cat([plain(b['image']),plain(b['lf'])],1).cuda()
            gt=plain(b['label'])[:,0].cuda().long()
            _,logits=model([x,t1,t2],step=1)
            loss=0.4*F.cross_entropy(logits,gt,weight=weights)+0.6*dice(logits,gt,softmax=True)
            assert torch.isfinite(loss)
            opt.zero_grad(set_to_none=True); loss.backward()
            norm=torch.nn.utils.clip_grad_norm_(module.parameters(),5.0,error_if_nonfinite=True)
            opt.step()
            if (step+1)%25==0:
                record=dict(step=step+1,loss=float(loss),grad_norm=float(norm),
                    elapsed=time.monotonic()-started,samples=[train.image_list[i] for i in indices])
                with (out/'train.jsonl').open('a') as f: f.write(json.dumps(record)+'\n')
                print('TRAIN',json.dumps(record),flush=True)
        torch.save(model.state_dict(),out/'final_model.pth')
    (out/'complete.json').write_text(json.dumps(dict(elapsed_seconds=time.monotonic()-started)))


if __name__=='__main__': main()
