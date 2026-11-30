"""Conservative, prediction-only correction of duplicated terminal spine labels.

Infer numbering from >=3 agreeing lumbar component anchors. Only change 8/9
pixels to 9 and 18/19 pixels to 19 in a ninth ordered component. Missing or
ambiguous component chains are left unchanged. No GT, text, or patient id input.
"""
import numpy as np
from scipy import ndimage


def restore_terminal_labels(prediction):
    prediction=np.asarray(prediction)
    if prediction.ndim!=2: raise ValueError('Expected a 2D class map')
    output=prediction.copy()
    decisions=[]
    for base in (0,10):
        family=(prediction>=base+1)&(prediction<=base+9)
        cc,n=ndimage.label(family,structure=np.ones((3,3)))
        sizes=np.bincount(cc.ravel()); sizes[0]=0
        if n<7: continue
        large=sorted(sizes[1:],reverse=True)[:9]
        threshold=max(16,0.12*np.median(large))
        parts=[]
        for idx in range(1,n+1):
            if sizes[idx]<threshold: continue
            where=cc==idx
            counts=np.bincount(prediction[where],minlength=20)
            cls=int(counts.argmax())
            if counts[cls]/sizes[idx]<0.6: continue
            parts.append(dict(id=idx,cls=cls-base,center=np.argwhere(where).mean(0)))
        if not 7<=len(parts)<=9: continue
        anchors=[p for p in parts if 1<=p['cls']<=5]
        if len({p['cls'] for p in anchors})<3: continue
        # Axis/direction are estimated solely from predicted lumbar numbering.
        ordered=sorted(anchors,key=lambda p:p['cls'])
        delta=ordered[-1]['center']-ordered[0]['center']
        axis=int(np.argmax(np.abs(delta))); sign=1 if delta[axis]>0 else -1
        parts.sort(key=lambda p:sign*p['center'][axis])
        offsets=[p['cls']-i for i,p in enumerate(parts) if 1<=p['cls']<=5]
        unique,counts=np.unique(offsets,return_counts=True)
        offset=int(unique[counts.argmax()])
        if counts.max()<3 or counts.max()/len(offsets)<0.75: continue
        positions=np.array([sign*p['center'][axis] for p in parts])
        gaps=np.diff(positions)
        typical=np.median(gaps)
        if typical<=0 or np.any(gaps<0.4*typical) or np.any(gaps>2.0*typical): continue
        # Require already correct middle/upper anchors too; do not shift a whole
        # sequence on the strength of lumbar labels alone.
        if not all(p['cls']==i+offset for i,p in enumerate(parts) if i+offset in (6,7)):
            continue
        for i,p in enumerate(parts):
            if i+offset!=9 or p['cls'] not in (8,9): continue
            change=(cc==p['id']) & np.isin(prediction,[base+8,base+9])
            changed=int(np.count_nonzero(change & (prediction!=base+9)))
            if changed:
                output[change]=base+9
                decisions.append(dict(target=base+9,pixels=changed,components=len(parts),
                                      agreeing_anchors=int(counts.max()),offset=offset))
    return output,decisions


def restore_with_disc_anchor(prediction):
    """Also split terminal vertebral numbering at an ordered T9/T10 disc.

    This handles touching vertebra components: fit the predicted disc's sloping
    superior edge, then relabel only existing 8/9 foreground superior to it.
    """
    output,decisions=restore_terminal_labels(prediction)
    if not any(d['target']==19 for d in decisions): return output,decisions
    disc=np.argwhere(output==19)
    lumbar=np.argwhere(output==15)
    if len(disc)<16 or len(lumbar)<16: return output,decisions
    delta=disc.mean(0)-lumbar.mean(0)
    axis=int(np.argmax(np.abs(delta))); other=1-axis
    sign=1 if delta[axis]>0 else -1
    if np.ptp(disc[:,other])<4: return output,decisions
    x=disc[:,other]; y=sign*disc[:,axis]
    slope,intercept=np.polyfit(x,y,1)
    margin=np.quantile(y-(slope*x+intercept),0.9)
    coords=np.indices(output.shape)
    superior=sign*coords[axis] > slope*coords[other]+intercept+margin
    change=np.isin(output,[8,9])&superior
    n=int(np.count_nonzero(change & (output!=9)))
    if n>=16:
        output[change]=9
        decisions.append(dict(target=9,pixels=n,method='ordered-disc-superior-edge'))
    return output,decisions
