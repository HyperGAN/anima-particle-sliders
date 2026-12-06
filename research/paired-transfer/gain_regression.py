"""Fit a one-dimensional caption gain from raw and quadratic neutral features."""
import numpy as np

RATIOS = (.5,.25,.125,.0625,.03125,.015625)


def feature_map(x,meta):
    z=(x-meta['location'])/meta['scale']
    raw=np.concatenate((z,z*z),axis=1)
    return (raw-meta['feature_mean'])/meta['feature_scale']


def path(x,y):
    loc=x.mean(0);scale=x.std(0).clip(1e-8)
    z=(x-loc)/scale
    raw=np.concatenate((z,z*z),axis=1)
    meta=dict(location=loc,scale=scale,feature_mean=raw.mean(0),feature_scale=raw.std(0).clip(1e-8))
    f=feature_map(x,meta)
    center=y.mean()
    if np.std(y)<1e-12:
        return [dict(**meta,center=center,weight=np.zeros(f.shape[1])) for _ in RATIOS]
    design=f/np.sqrt(len(x));labels=(y-center)/np.sqrt(len(x))
    grad_at_zero=design.T@labels
    strength=np.max(np.abs(grad_at_zero))
    lipschitz=np.linalg.norm(design,ord=2)**2
    beta=np.zeros(f.shape[1]);models=[]
    for ratio in RATIOS:
        accel=beta.copy();momentum=1.
        cutoff=ratio*strength/lipschitz
        for _ in range(400):
            step=accel-(design.T@(design@accel-labels))/lipschitz
            next_beta=np.sign(step)*np.maximum(np.abs(step)-cutoff,0.)
            if np.max(np.abs(next_beta-beta))<1e-7:
                beta=next_beta;break
            next_momentum=(1+(1+4*momentum**2)**.5)/2
            accel=next_beta+(momentum-1)/next_momentum*(next_beta-beta)
            beta=next_beta;momentum=next_momentum
        models.append(dict(**meta,center=center,weight=beta.copy()))
    return models


def index(model,x):
    return model['center']+feature_map(x,model)@model['weight']


def folds(n,seed):
    return np.array_split(np.random.default_rng(seed).permutation(n),8)


def fit_gate(x,y,seed):
    partitions=folds(len(x),seed)
    oof=np.empty((len(RATIOS),len(x)))
    for idx,test in enumerate(partitions):
        train=np.concatenate([group for j,group in enumerate(partitions) if j!=idx])
        fit=path(x[train],y[train])
        for i,m in enumerate(fit):oof[i,test]=index(m,x[test])
    choice=int(np.argmin(((oof-y[None])**2).mean(1)))
    model=path(x,y)[choice]
    knots=oof[choice]
    distances=np.abs(knots[:,None]-knots[None,:])
    positive=distances[distances>1e-10]
    width=max(float(np.median(positive)) if len(positive) else 0.,1e-6)
    kernel=np.exp(-.5*(distances/width)**2)
    # Fit a smooth correction to a linear extrapolation. OOF indices prevent
    # the calibrator from seeing the full-data Lasso's in-sample predictions.
    residual=y-knots
    coeff=np.linalg.solve(kernel+.02*len(y)*np.eye(len(y)),residual)
    return dict(**model,knots=knots,width=width,coeff=coeff,penalty_ratio=RATIOS[choice])


def predict_gate(model,x):
    v=index(model,x)
    kernel=np.exp(-.5*((v[:,None]-model['knots'][None,:])/model['width'])**2)
    return v+kernel@model['coeff']


def nested_gate(x,y,seed):
    outer=folds(len(x),seed+41)
    predicted=np.empty(len(y))
    for i,test in enumerate(outer):
        train=np.concatenate([group for j,group in enumerate(outer) if j!=i])
        model=fit_gate(x[train],y[train],seed+80+i)
        predicted[test]=predict_gate(model,x[test])
    return fit_gate(x,y,seed),predicted
