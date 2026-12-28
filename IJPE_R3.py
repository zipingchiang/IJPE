import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import argparse,json
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.preprocessing import StandardScaler,PolynomialFeatures
from sklearn.model_selection import train_test_split,KFold
from sklearn.metrics import r2_score,mean_squared_error,mean_absolute_error
from scipy.linalg import solve
from scipy.optimize import minimize
from threadpoolctl import threadpool_limits
threadpool_limits(1)
FEATURES=['Mr','ALT','ESAL']

CONFIGS=[
 dict(name='raw_cnn',poly=False,ch=6,width=12,k=3),
 dict(name='poly2_cnn',poly=True,ch=8,width=16,k=3),
 dict(name='poly2_pointwise',poly=True,ch=8,width=12,k=1),
]
CHECKPOINTS=(0,15,45,100)
SOURCE_EPOCHS=140


READOUTS=[('cnn',None,None),('local_narrow',.14,1.5),('local_medium',.24,1.5),('local_regularized',.24,5.),('group_narrow',.10,1.5),('group_medium',.16,3.),('frozen_local',.14,1.5),('frozen_group',.10,2.5),('frozen_regularized',.24,5.)]
METHODS=['Direct','Transfer']
def relu(a):return np.maximum(a,0)
def conv(x,w,b):

    p=w.shape[0]//2
    xp=np.pad(x,((0,0),(p,p),(0,0))) if p else x
    win=np.lib.stride_tricks.sliding_window_view(xp,w.shape[0],axis=1).transpose(0,1,3,2)
    col=np.ascontiguousarray(win).reshape(x.shape[0]*x.shape[1],-1)
    return (col@w.reshape(-1,w.shape[-1])+b).reshape(x.shape[0],x.shape[1],-1),(x.shape,col)
def convback(g,w,cache):
    shape,col=cache; n,l,ci=shape;k,_,co=w.shape;p=k//2
    gf=g.reshape(-1,co);dw=(col.T@gf).reshape(w.shape);db=gf.sum(axis=0)
    dcol=(gf@w.reshape(-1,co).T).reshape(n,l,k,ci)
    dx=np.zeros((n,l+2*p,ci))
    for j in range(k):dx[:,j:j+l,:]+=dcol[:,:,j,:]
    return dx[:,p:p+l,:],dw,db
class ResNet:
    def __init__(self,L,c,seed):
        rng=np.random.default_rng(seed); h=c['ch'];k=c['k'];u=c['width']
        def w(shape,fan):return rng.normal(0,np.sqrt(2/fan),shape)
        self.p={'w0':w((k,1,h),k),'b0':np.zeros(h),'w1':w((k,h,h),k*h),
          'b1':np.zeros(h),'w2':w((k,h,h),k*h)*.3,'b2':np.zeros(h),
          'wh':w((L*h,u),L*h),'bh':np.zeros(u),'wo':w((u,1),u)*.1,'bo':np.zeros(1)}
    def copy(self):q=object.__new__(ResNet);q.p={k:v.copy() for k,v in self.p.items()};return q
    def forward(self,x):
        p=self.p
        a,t0=conv(x,p['w0'],p['b0']); h0=relu(a)
        b,t1=conv(h0,p['w1'],p['b1']); h1=relu(b)
        c,t2=conv(h1,p['w2'],p['b2']); z=h0+c;h2=relu(z)
        flat=h2.reshape(len(x),-1); h3=flat@p['wh']+p['bh'];hidden=relu(h3)
        out=(hidden@p['wo']+p['bo']).ravel()
        return out,hidden,(a,t0,b,t1,t2,z,flat,h3,hidden,h2.shape)
    def grad(self,x,y):
        p=self.p; pred,h,cache=self.forward(x)
        a,t0,b,t1,t2,z,flat,h3,hidden,shape=cache
        delta=2*(pred-y)[:,None]/len(y)
        g={'wo':hidden.T@delta,'bo':delta.sum(axis=0)}
        gh=(delta@p['wo'].T)*(h3>0)
        g.update(wh=flat.T@gh,bh=gh.sum(axis=0))
        gz=(gh@p['wh'].T).reshape(shape)*(z>0)
        q,g['w2'],g['b2']=convback(gz,p['w2'],t2)
        q,g['w1'],g['b1']=convback(q*(b>0),p['w1'],t1)
        _,g['w0'],g['b0']=convback((q+gz)*(a>0),p['w0'],t0)
        return g
    def fit(self,x,y,epochs,lr=.004,wd=.006,checkpoints=()):
        m={k:np.zeros_like(v) for k,v in self.p.items()}
        v={k:np.zeros_like(q) for k,q in self.p.items()}
        states={0:self.copy()} if 0 in checkpoints else {}
        for ep in range(1,epochs+1):
            gs=self.grad(x,y)
            for k in self.p:
                g=gs[k]+(wd*self.p[k] if k.startswith('w') else 0)
                m[k]=.9*m[k]+.1*g;v[k]=.999*v[k]+.001*g*g
                self.p[k]-=lr*(m[k]/(1-.9**ep))/(np.sqrt(v[k]/(1-.999**ep))+1e-8)
            if ep in checkpoints:states[ep]=self.copy()
        return states
class Transform:
    def __init__(self,x,y,poly):
        self.raw=StandardScaler().fit(x);a=self.raw.transform(x)
        self.poly=PolynomialFeatures(2,include_bias=False) if poly else None
        if self.poly is not None:a=self.poly.fit_transform(a)
        self.scale=StandardScaler().fit(a);self.mean=float(y.mean());self.sd=max(float(y.std()),1.)
    def x(self,x):
        a=self.raw.transform(x)
        if self.poly is not None:a=self.poly.transform(a)
        return self.scale.transform(a)[:,:,None]
    def y(self,y):return (y-self.mean)/self.sd
    def decode(self,y):return np.clip(self.mean+self.sd*y,0,100)
def local_basis(x,band,centers=None):


    m=x[:,0];a=(x[:,1]-125.)/25.;e=x[:,2]/1e6

    r=np.exp(-.5*((e[:,None]-(np.linspace(.35,2.25,13) if centers is None else centers)[None,:])/band)**2)
    return np.column_stack([e,a,m,e*e,a*e,m*e,m*a,r,r*a[:,None],.30*r*m[:,None]])
def ridge_readout(model,t,x,y,z,band,alpha,kind,frozen):
    X=t.x(x);Z=t.x(z)
    _,h,_=model.forward(X);_,hz,_=model.forward(Z)


    hs=StandardScaler().fit(h);h=hs.transform(h)*.45;hz=hs.transform(hz)*.45
    xx=x.copy();zz=z.copy();xx[:,0]=t.raw.transform(x)[:,0];zz[:,0]=t.raw.transform(z)[:,0]
    centers=np.unique(x[:,2]/1e6) if "group" in kind else None
    b=local_basis(xx,band,centers);bz=local_basis(zz,band,centers)


    bmu=b.mean(axis=0);b=b-bmu;bz=bz-bmu
    design=np.column_stack([h,b]);query=np.column_stack([hz,bz])
    if kind.startswith("frozen"):
        fp,fh,_=frozen.forward(X);fq,fz,_=frozen.forward(Z)
        fs=StandardScaler().fit(fh);fm=fp.mean()
        design=np.column_stack([design,.30*fs.transform(fh),.70*(fp-fm)])
        query=np.column_stack([query,.30*fs.transform(fz),.70*(fq-fm)])
    target=t.y(y);p=solve(design.T@design+alpha*np.eye(design.shape[1]),design.T@target,assume_a='pos')
    return t.decode(query@p)
def source_model(c,x,y,seed):
    t=Transform(x,y,c['poly']);X=t.x(x)
    model=ResNet(X.shape[1],c,seed)
    model.fit(X,t.y(y),SOURCE_EPOCHS,lr=.004)
    return model
def pair(c,src,x,y,z,seed):
    t=Transform(x,y,c['poly']);X=t.x(x);Z=t.x(z)
    data=np.zeros((len(z),len(CHECKPOINTS),len(READOUTS),2))
    for mi,method in enumerate(METHODS):
        model=ResNet(X.shape[1],c,seed) if method=='Direct' else src.copy()
        frozen=model.copy()
        states=model.fit(X,t.y(y),max(CHECKPOINTS),lr=.003,checkpoints=CHECKPOINTS)
        for ei,ep in enumerate(CHECKPOINTS):
            f=states[ep]
            data[:,ei,0,mi]=t.decode(f.forward(Z)[0])
            for ri,(name,bw,alpha) in enumerate(READOUTS[1:],start=1):
                data[:,ei,ri,mi]=ridge_readout(f,t,x,y,z,bw,alpha,name,frozen)
    return data
def convex_weights(oof,y,penalty=3.):
    n=oof.shape[1];p=np.ones(n)/n
    f=lambda w:np.mean((oof@w-y)**2)+penalty*np.sum((w-p)**2)
    j=lambda w:2*oof.T@(oof@w-y)/len(y)+2*penalty*(w-p)
    z=minimize(f,p,jac=j,method='SLSQP',bounds=[(0,1)]*n,constraints=[{'type':'eq','fun':lambda w:w.sum()-1,'jac':lambda w:np.ones(n)}],options={'ftol':1e-10,'maxiter':200})
    if not z.success:raise RuntimeError(z.message)
    w=np.maximum(z.x,0);return w/w.sum()
def score(y,p):
    return dict(R2=r2_score(y,p),RMSE=mean_squared_error(y,p)**.5,MAE=mean_absolute_error(y,p))
def run_seed(p,seed,out,target_n=63):
    d=pd.read_csv(p);assert len(d)==403 and d.PCI.eq(100).sum()==3
    a=d.query('D==0').reset_index(drop=True);b=d.query('D==1').reset_index(drop=True)
    si,_=train_test_split(np.arange(len(a)),test_size=.3,random_state=seed)
    ti,tt=train_test_split(np.arange(len(b)),test_size=.3,random_state=seed)
    assert 6<=target_n<=len(ti)
    ti=ti[:target_n]
    xs=a.iloc[si][FEATURES].to_numpy(float);ys=a.iloc[si].PCI.to_numpy(float)
    x=b.iloc[ti][FEATURES].to_numpy(float);y=b.iloc[ti].PCI.to_numpy(float)
    z=b.iloc[tt][FEATURES].to_numpy(float);obs=b.iloc[tt].PCI.to_numpy(float)
    n=len(CONFIGS);e=len(CHECKPOINTS);r=len(READOUTS)
    oof=np.full((len(x),n,e,r,2),np.nan);final=np.zeros((len(z),n,e,r,2))
    folds=list(KFold(3,shuffle=True,random_state=seed+2026).split(x))
    for ci,c in enumerate(CONFIGS):
        ss=seed+1000*ci
        src=source_model(c,xs,ys,ss)
        for tr,va in folds:oof[va,ci]=pair(c,src,x[tr],y[tr],x[va],ss)
        final[:,ci]=pair(c,src,x,y,z,ss)
    assert np.isfinite(final).all() and np.isfinite(oof).all()
    rows=[];preds=[];cvs=[]
    err=((oof-y[:,None,None,None,None])**2).mean(axis=0)
    for ci,c in enumerate(CONFIGS):
        for ei,ep in enumerate(CHECKPOINTS):
            for ri,(name,_,_) in enumerate(READOUTS):
                for mi,method in enumerate(METHODS):
                    cvs.append(dict(Seed=seed,Member=c['name'],Epoch=ep,Readout=name,Method=method,Inner_RMSE=err[ci,ei,ri,mi]**.5))



    for fam,choices in [('Pure_ResNet_ensemble',[0]),('Structured_ResNet_ensemble',[1,2,3]),('Adaptive_ResNet_ensemble',list(range(1,len(READOUTS))))]:
        selected={}
        for mi,method in enumerate(METHODS):
            selected[mi]=[]
            for ci in range(n):

                ei,ri=min(((ei,ri) for ei in range(e) for ri in choices if not (ei==0 and ri==0)),key=lambda q:err[ci,q[0],q[1],mi])
                selected[mi].append((ci,ei,ri))
        for method,mi,settings_mi in [('Direct',0,0),('Transfer',1,1),('Direct_matched_to_transfer',0,1)]:
            configs=selected[settings_mi]
            oo=np.column_stack([oof[:,ci,ei,ri,mi] for ci,ei,ri in configs])
            zz=np.column_stack([final[:,ci,ei,ri,mi] for ci,ei,ri in configs])


            if method=='Direct_matched_to_transfer':
                ot=np.column_stack([oof[:,ci,ei,ri,1] for ci,ei,ri in configs]);w=convex_weights(ot,y)
            else:w=convex_weights(oo,y)
            ph=zz@w
            settings=[dict(**CONFIGS[ci],epoch=CHECKPOINTS[ei],readout=READOUTS[ri][0],band=READOUTS[ri][1],alpha=READOUTS[ri][2],weight=float(weight)) for (ci,ei,ri),weight in zip(configs,w)]
            rows.append(dict(Seed=seed,Family=fam,Method=method,**score(obs,ph),Inner_RMSE=float(np.sqrt(np.mean((oo@w-y)**2))),Settings=json.dumps(settings)))
            preds.extend(dict(Seed=seed,Family=fam,Method=method,Target_Group_Row_Index=int(j),Observed_PCI=o,Predicted_PCI=v) for j,o,v in zip(tt,obs,ph))



    cfgs=[(ci,ei,ri,mi) for mi in (0,1) for (ci,ei,ri) in selected[mi]]
    oo=np.column_stack([oof[:,ci,ei,ri,mi] for ci,ei,ri,mi in cfgs])
    zz=np.column_stack([final[:,ci,ei,ri,mi] for ci,ei,ri,mi in cfgs])
    for method,ids in [('Direct',list(range(n))),('Transfer',list(range(2*n)))]:
        w=convex_weights(oo[:,ids],y);ph=zz[:,ids]@w
        settings=[dict(**CONFIGS[ci],epoch=CHECKPOINTS[ei],readout=READOUTS[ri][0],initialization=METHODS[mi],weight=float(weight)) for (ci,ei,ri,mi),weight in zip([cfgs[j] for j in ids],w)]
        rows.append(dict(Seed=seed,Family='Selective_ResNet_ensemble',Method=method,**score(obs,ph),Inner_RMSE=float(np.sqrt(np.mean((oo[:,ids]@w-y)**2))),Active_source_weight=float(sum(weight for j,weight in zip(ids,w) if j>=n)),Settings=json.dumps(settings)))
        preds.extend(dict(Seed=seed,Family='Selective_ResNet_ensemble',Method=method,Target_Group_Row_Index=int(j),Observed_PCI=o,Predicted_PCI=v) for j,o,v in zip(tt,obs,ph))

    for ci,c in enumerate(CONFIGS):
        for mi,method in enumerate(METHODS):
            ei=min(range(1,e),key=lambda ei:err[ci,ei,0,mi])
            ph=final[:,ci,ei,0,mi]
            rows.append(dict(Seed=seed,Family='Standalone_'+c['name'],Method=method,**score(obs,ph),Inner_RMSE=float(err[ci,ei,0,mi]**.5),Settings=json.dumps(dict(**c,epoch=CHECKPOINTS[ei]))))
            preds.extend(dict(Seed=seed,Family='Standalone_'+c['name'],Method=method,Target_Group_Row_Index=int(j),Observed_PCI=o,Predicted_PCI=v) for j,o,v in zip(tt,obs,ph))
    out.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(rows).assign(Target_train_n=target_n).to_csv(out/f'metrics_{seed}.csv',index=False);pd.DataFrame(preds).assign(Target_train_n=target_n).to_csv(out/f'predictions_{seed}.csv',index=False);pd.DataFrame(cvs).assign(Target_train_n=target_n).to_csv(out/f'inner_cv_{seed}.csv',index=False)
    pd.DataFrame(dict(Seed=seed,Target_Group_Row_Index=ti)).to_csv(out/f'target_train_{seed}.csv',index=False)
    print(pd.DataFrame(rows).drop(columns='Settings').to_string(index=False),flush=True)



import warnings, functools
from scipy.optimize import curve_fit, OptimizeWarning
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import GridSearchCV
from sklearn.tree import DecisionTreeRegressor, export_text, plot_tree
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
SEED=42
FEATURE_COLS=FEATURES
DIAGNOSTIC_FEATURE_COLS=FEATURES+["AGE"]
TARGET_COL="PCI"
GROUP_COL="D"
def calc_metrics(y_true, y_pred):
    residuals = y_true - y_pred
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)

    metrics = {
        "R2": float(r2),
        "MSE": float(mse),
        "RMSE": float(rmse),
        "MAE": float(mae),
        "Residual_Mean": float(np.mean(residuals)),
        "Residual_STD": float(np.std(residuals, ddof=1)) if len(residuals) > 1 else 0.0,
        "Residual_Min": float(np.min(residuals)),
        "Residual_Max": float(np.max(residuals)),
    }
    return metrics, residuals



def print_metrics(metrics, title="Metrics"):
    print(f"\n{title}")
    for k, v in metrics.items():
        print(f"{k}: {v:.3f}" if k == "R2" else f"{k}: {v:.6f}")


AGE_REF = 1.0


def pci_eq1_no_age(X, p1, p2, p3, p4, p5, p6):
    Mr, ALT, ESAL = X
    rho = np.maximum(p1 + p2 * Mr + p3 * ALT, 1e-12)
    beta = np.maximum(p4 * Mr**p5 * ALT**p6, 1e-12)
    return 100.0 - 60.0 * (ESAL / rho)**beta


def pci_eq1_age(X, p1, p2, p3, p4, p5, p6, a_age):
    Mr, ALT, ESAL, AGE = X
    return pci_eq1_no_age((Mr, ALT, ESAL), p1, p2, p3, p4, p5, p6) - a_age * AGE


def pci_eq1_age_dummy_both(X, p1, p2, p3, p4, p5, p6, a_age, p7_D_rho, p8_D_beta):
    Mr, ALT, ESAL, AGE, D = X
    rho = np.maximum(p1 + p2 * Mr + p3 * ALT + p7_D_rho * D, 1e-12)
    beta_scale = np.maximum(p4 + p8_D_beta * D, 1e-12)
    beta = np.maximum(beta_scale * Mr**p5 * ALT**p6, 1e-12)
    return 100.0 - 60.0 * (ESAL / rho)**beta - a_age * AGE


def pci_eq1_age_multiplicative(X, p1, p2, p3, p4, p5, p6, b_age):
    Mr, ALT, ESAL, AGE = X
    rho = np.maximum(p1 + p2 * Mr + p3 * ALT, 1e-12)
    beta = np.maximum(p4 * Mr**p5 * ALT**p6, 1e-12)
    age_ratio = np.maximum(AGE / AGE_REF, 1e-12)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        damage = 60.0 * (ESAL / rho)**beta * age_ratio**b_age
    return 100.0 - damage


def pci_eq1_age_multiplicative_dummy_both(
    X, p1, p2, p3, p4, p5, p6, b_age, p7_D_rho, p8_D_beta
):
    Mr, ALT, ESAL, AGE, D = X
    rho = np.maximum(p1 + p2 * Mr + p3 * ALT + p7_D_rho * D, 1e-12)
    beta_scale = np.maximum(p4 + p8_D_beta * D, 1e-12)
    beta = np.maximum(beta_scale * Mr**p5 * ALT**p6, 1e-12)
    age_ratio = np.maximum(AGE / AGE_REF, 1e-12)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        damage = 60.0 * (ESAL / rho)**beta * age_ratio**b_age
    return 100.0 - damage


def pci_age_only(age, alpha, exponent):

    return 100.0 - alpha * np.maximum(np.asarray(age) / AGE_REF, 0.0)**exponent


def _fit_curve_multistart(func, X, y, p0, bounds, maxfev=1500000, n_starts=12):

    rng = np.random.default_rng(SEED)
    lo = np.asarray(bounds[0], dtype=float)
    hi = np.asarray(bounds[1], dtype=float)
    p0 = np.asarray(p0, dtype=float)
    starts = [p0]
    for _ in range(max(0, n_starts - 1)):
        z = p0.copy()
        for j in range(len(z)):
            if np.isfinite(lo[j]) and np.isfinite(hi[j]):
                span = hi[j] - lo[j]
                if span <= 0:
                    continue
                jitter = rng.normal(0, 0.08) * span
                z[j] = np.clip(z[j] + jitter, lo[j] + 1e-12, hi[j] - 1e-12)
        starts.append(z)

    best = None
    best_rss = np.inf
    for start in starts:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", OptimizeWarning)
                params, pcov = curve_fit(
                    func, X, y, p0=start, bounds=bounds, maxfev=maxfev
                )
            pred = func(X, *params)
            rss = float(np.sum((y - pred) ** 2))
            if np.isfinite(rss) and rss < best_rss:
                best = (params, pcov)
                best_rss = rss
        except Exception:
            pass
    if best is None:
        raise RuntimeError("Nonlinear regression failed for all starting values.")
    return best


def information_criteria(y_true, y_pred, k):
    n = len(y_true)
    rss = float(np.sum((np.asarray(y_true) - np.asarray(y_pred)) ** 2))
    rss = max(rss, 1e-12)
    aic = n * np.log(rss / n) + 2 * k
    bic = n * np.log(rss / n) + k * np.log(n)
    return float(aic), float(bic)



BASE_P0 = [1.65e6, 3500, 1200, 0.023, 0.20, 0.65]
BASE_LO = [1e3, 0, 0, 1e-8, 0, 0]
BASE_HI = [1e8, 1e5, 1e5, 10, 5, 5]
BASE_NAMES = ["p1", "p2", "p3", "p4", "p5", "p6"]


def _fit_nonlinear_variant(df, group_name, age_mode="none", pooled=False):
    cols = FEATURE_COLS[:3]
    p0, lo, hi, names = BASE_P0.copy(), BASE_LO.copy(), BASE_HI.copy(), BASE_NAMES.copy()
    if age_mode == "none":
        func = pci_eq1_no_age
    elif age_mode in ("additive", "multiplicative"):
        cols = DIAGNOSTIC_FEATURE_COLS.copy()
        p0 += [0.25 if age_mode == "additive" else 0.10]
        lo += [0.0]
        hi += [10.0 if age_mode == "additive" else 5.0]
        names += ["a_age_PCI_per_year" if age_mode == "additive" else "b_age_exponent"]
        func = pci_eq1_age if age_mode == "additive" else pci_eq1_age_multiplicative
    else:
        raise ValueError("Unknown age model")
    if pooled:
        if age_mode == "none":
            raise ValueError("Pooled model requires AGE")
        cols += [GROUP_COL]
        p0 += [0.0, 0.0]
        lo += [-1e8, -10.0]
        hi += [1e8, 10.0]
        names += ["p7_D_rho", "p8_D_beta"]
        func = (pci_eq1_age_dummy_both if age_mode == "additive"
                else pci_eq1_age_multiplicative_dummy_both)

    X = tuple(df[c].to_numpy(dtype=float) for c in cols)
    y = df[TARGET_COL].to_numpy(dtype=float)
    params, pcov = _fit_curve_multistart(func, X, y, p0, (lo, hi),
                                        maxfev=3000000 if pooled else 1500000)
    pred = func(X, *params)
    metrics, residuals = calc_metrics(y, pred)
    aic, bic = information_criteria(y, pred, len(params))
    metrics.update({"AIC": aic, "BIC": bic, "N": len(y)})
    print("\n" + "=" * 90)
    print(f"{group_name} | {age_mode} age, pooled={pooled}")
    if age_mode == "additive":
        print("PCI = 100 - 60*(ESAL/rho)^beta - a_age*AGE")
        print(f"a_age = {params[6]:.8f} PCI/year")
    elif age_mode == "multiplicative":
        print("PCI = 100 - 60*(ESAL/rho)^beta*(AGE/1 year)^b_age")
        print(f"b_age = {params[6]:.8f} (dimensionless)")
    else:
        print("PCI = 100 - 60*(ESAL/rho)^beta")
    rho = f"{params[0]:.6f} + {params[1]:.6f}*Mr + {params[2]:.6f}*ALT"
    scale = f"{params[3]:.8f}"
    if pooled:
        rho += f" + ({params[7]:.6f})*D"
        scale = f"({scale} + ({params[8]:.8f})*D)"
    print(f"rho = {rho}")
    print(f"beta = {scale} * Mr^{params[4]:.6f} * ALT^{params[5]:.6f}")
    print_metrics(metrics, "All-data calibration metrics")
    result_df = df.copy()
    result_df["PCI_pred"] = pred
    result_df["Residual"] = residuals
    return {"params": params, "pcov": pcov, "metrics": metrics,
            "pred": pred, "y": y, "result_df": result_df,
            "param_table": pd.DataFrame({"Parameter": names, "Value": params})}


def fit_group_nonlinear(df, group_name="Type 1", use_age=True):
    return _fit_nonlinear_variant(df, group_name, "additive" if use_age else "none")


def fit_group_nonlinear_age_multiplicative(df, group_name="Type 1"):
    return _fit_nonlinear_variant(df, group_name, "multiplicative")


def fit_unified_age_multiplicative_model(df):
    return _fit_nonlinear_variant(df, "Unified", "multiplicative", pooled=True)


def fit_unified_age_model(df):
    return _fit_nonlinear_variant(df, "Unified", "additive", pooled=True)


def fit_group_age_only(df, group_name):
    age = df["AGE"].to_numpy(dtype=float)
    y = df[TARGET_COL].to_numpy(dtype=float)
    params, pcov = curve_fit(pci_age_only, age, y, p0=[5.0, 1.0],
                             bounds=([0.0, 0.01], [100.0, 5.0]), maxfev=100000)
    pred = pci_age_only(age, *params)
    metrics, residuals = calc_metrics(y, pred)
    aic, bic = information_criteria(y, pred, len(params))
    metrics.update({"AIC": aic, "BIC": bic, "N": len(y)})
    print_metrics(metrics, f"{group_name} | Age-only all-data calibration")
    result_df = df.copy()
    result_df["PCI_pred"] = pred
    result_df["Residual"] = residuals
    return {"params": params, "pcov": pcov, "metrics": metrics,
            "pred": pred, "y": y, "result_df": result_df,
            "param_table": pd.DataFrame({"Parameter": ["alpha", "exponent"], "Value": params})}


def original_law(X,p1,p2,p3,p4,p5,p6):
    m,a,e=X
    rho=np.maximum(p1+p2*m+p3*a,1e-12)
    beta=np.maximum(p4*m**p5*a**p6,1e-12)
    return 100.-60.*(e/rho)**beta
def original_fit(x,y):
    p0=np.array([1.65e6,3500,1200,.023,.20,.65])
    lo=np.array([1e3,0,0,1e-8,0,0]);hi=np.array([1e8,1e5,1e5,10,5,5])
    rng=np.random.default_rng(42);starts=[p0]
    for _ in range(11):
        q=p0.copy()
        for j in range(len(q)):
            q[j]=np.clip(q[j]+rng.normal(0,.08)*(hi[j]-lo[j]),lo[j]+1e-12,hi[j]-1e-12)
        starts.append(q)
    best=None;rss=np.inf
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning);warnings.simplefilter('ignore',OptimizeWarning)
        for init in starts:
            try:
                fit,_=curve_fit(original_law,tuple(x.T),y,p0=init,bounds=(lo,hi),maxfev=1500000)
                ss=np.sum((original_law(tuple(x.T),*fit)-y)**2)
                if np.isfinite(ss) and ss<rss:best,rss=fit,ss
            except (ValueError,RuntimeError,FloatingPointError):pass
    assert best is not None
    return best


from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.model_selection import train_test_split, KFold
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
threadpool_limits(1)
LAYERS = (8, 6, 4)
ALPHAS = (0.01, 0.1, 1.0)
def estimate(x, y, z, alpha, seed):
    sx, sy = StandardScaler().fit(x), StandardScaler().fit(y.reshape(-1, 1))
    net = MLPRegressor(hidden_layer_sizes=LAYERS, activation='relu',
                       solver='lbfgs', alpha=alpha, max_iter=1000,
                       max_fun=15000, tol=1e-6, random_state=seed)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always', ConvergenceWarning)
        net.fit(sx.transform(x), sy.transform(y.reshape(-1, 1)).ravel())
    pred = sy.inverse_transform(net.predict(sx.transform(z)).reshape(-1, 1)).ravel()
    return np.clip(pred, 0, 100), net.n_iter_, sum(issubclass(w.category, ConvergenceWarning) for w in caught)
def run_mlp(data, out, seed0=42, repeats=30, ns=(20, 40, 63)):
    d = pd.read_csv(data)
    assert len(d) == 403 and d.PCI.eq(100).sum() == 3
    b = d.query('D==1').reset_index(drop=True)
    assert len(b) == 91
    metrics, predictions, choices, membership = [], [], [], []
    for n in ns:
        for seed in range(seed0, seed0+repeats):
            ti, tt = train_test_split(np.arange(len(b)), test_size=.3, random_state=seed)
            assert 3 <= n <= len(ti)
            ti = ti[:n]
            x, y = b.iloc[ti][FEATURES].to_numpy(float), b.iloc[ti].PCI.to_numpy(float)
            z, obs = b.iloc[tt][FEATURES].to_numpy(float), b.iloc[tt].PCI.to_numpy(float)
            folds = list(KFold(3, shuffle=True, random_state=seed+2026).split(x))
            errs = []
            for a in ALPHAS:
                oof = np.full(n, np.nan); warnings_n = 0
                for tr, va in folds:
                    oof[va], _, w = estimate(x[tr], y[tr], x[va], a, seed)
                    warnings_n += w
                mse = float(np.mean((oof-y)**2)); errs.append(mse)
                choices.append(dict(Target_train_n=n, Seed=seed, Alpha=a, OOF_RMSE=mse**.5, Inner_Convergence_Warnings=warnings_n))
            a = ALPHAS[int(np.argmin(errs))]
            p, iterations, cw = estimate(x, y, z, a, seed)
            metrics.append(dict(Target_train_n=n, Seed=seed, Family='Compact_MLP', Method='Direct', R2=r2_score(obs,p), RMSE=mean_squared_error(obs,p)**.5, MAE=mean_absolute_error(obs,p), Alpha=a, Inner_RMSE=min(errs)**.5, Iterations=iterations, Convergence_Warnings=cw))
            predictions.extend(dict(Target_train_n=n, Seed=seed, Target_Group_Row_Index=int(j), Observed_PCI=o, Predicted_PCI=v) for j,o,v in zip(tt,obs,p))
            membership.extend(dict(Seed=seed, Target_train_n=n, Target_Group_Row_Index=int(j), Role=role) for ids,role in [(ti,'Train'),(tt,'Test')] for j in ids)
        print(f'Finished n={n}: {repeats} repeated holdouts', flush=True)
    out.mkdir(parents=True, exist_ok=True)
    m = pd.DataFrame(metrics)
    m.to_csv(out/'MLP_runs.csv',index=False); pd.DataFrame(predictions).to_csv(out/'MLP_predictions.csv',index=False)
    pd.DataFrame(choices).to_csv(out/'MLP_inner_cv.csv',index=False); pd.DataFrame(membership).to_csv(out/'MLP_split_membership.csv',index=False)
    s = m.groupby(['Target_train_n','Family','Method']).agg(N=('Seed','size'),R2_mean=('R2','mean'),R2_SD=('R2','std'),R2_max=('R2','max'),R2_above_085=('R2',lambda q:(q>.85).sum()),RMSE_mean=('RMSE','mean'),MAE_mean=('MAE','mean')).reset_index()
    s.to_csv(out/'MLP_summary.csv',index=False)
    print(s.round(4).to_string(index=False))


OPS=('add','sub','mul','pdiv')
def size(t):return 1 if not isinstance(t,tuple) else 1+size(t[1])+size(t[2])
def expr(t):
 if isinstance(t,tuple):return f'{t[0]}({expr(t[1])},{expr(t[2])})'
 return t if isinstance(t,str) else f'{t:.8g}'
def latex(t):
 if isinstance(t,tuple):
  op,a,b=t
  if op=='pdiv':return r'\operatorname{pdiv}\left('+latex(a)+','+latex(b)+r'\right)'
  return r'\left('+latex(a)+{'add':'+','sub':'-','mul':r'\cdot '}[op]+latex(b)+r'\right)'
 return {'Mr':r'z_{M_r,g}','ALT':r'z_{\mathrm{ALT},g}','ESAL':r'z_{E,g}'}.get(t,str(t))
def paths(t,p=()):
 yield p
 if isinstance(t,tuple):
  yield from paths(t[1],p+(1,));yield from paths(t[2],p+(2,))
def get(t,p):
 for i in p:t=t[i]
 return t
def replace(t,p,v):
 if not p:return v
 i=p[0];return (t[0],replace(t[1],p[1:],v) if i==1 else t[1],replace(t[2],p[1:],v) if i==2 else t[2])
def run_symbolic(data, output, d):
 r=np.random.default_rng(42);df=pd.read_csv(data).query('D==@d').reset_index(drop=True)
 X=df[list(FEATURES)].to_numpy(float);y=df.PCI.to_numpy(float)
 tr,te=train_test_split(np.arange(len(df)),test_size=.3,random_state=42)
 scaler=MinMaxScaler().fit(X[tr]);x=scaler.transform(X[tr]);xt=scaler.transform(X[te]);yt=y[tr]
 def terminal():return FEATURES[r.integers(3)] if r.random()<.75 else round(float(r.uniform(-5,5)),8)
 def grow(depth,full=False):
  if depth==0 or (not full and r.random()<.45):return terminal()
  return (OPS[r.integers(4)],grow(depth-1,full),grow(depth-1,full))
 def initial():return (OPS[r.integers(4)],grow(int(r.integers(1,3)),bool(r.integers(2))),grow(int(r.integers(1,3)),bool(r.integers(2))))
 def evaluator(matrix):
  @functools.lru_cache(maxsize=15000)
  def ev(t):
   if isinstance(t,str):return matrix[:,FEATURES.index(t)]
   if not isinstance(t,tuple):return np.full(len(matrix),float(t))
   op,a,b=t;aa=ev(a);bb=ev(b)
   with np.errstate(over='ignore',invalid='ignore',divide='ignore'):
    if op=='add':v=aa+bb
    elif op=='sub':v=aa-bb
    elif op=='mul':v=aa*bb
    else:v=np.divide(aa,bb,out=np.ones_like(aa),where=np.abs(bb)>.001)
   return np.clip(np.nan_to_num(v,nan=1e12,posinf=1e12,neginf=-1e12),-1e12,1e12)
  return ev
 ev=evaluator(x);population=[initial() for _ in range(4000)];best=None;best_err=np.inf
 for gen in range(40):
  sample=r.choice(len(yt),size=int(.90*len(yt)),replace=False)
  sizes=np.array([size(t) for t in population]);values=np.asarray([ev(t) for t in population])
  loss=((values-yt)**2).mean(axis=1);fitness=((values[:,sample]-yt[sample])**2).mean(axis=1)+.03*sizes
  ix=int(np.argmin(loss))
  if loss[ix]<best_err:best=population[ix];best_err=float(loss[ix])
  if gen%5==0 or gen==39:print(d,gen,best_err,size(best),flush=True)
  if gen==39:break
  def pick():
   inds=r.integers(0,len(population),20);return population[inds[np.argmin(fitness[inds])]]
  new=[best]
  while len(new)<4000:
   t=pick();p=list(paths(t));q=p[r.integers(len(p))];u=r.random()
   if u<.65:
    donor=pick();ds=list(paths(donor));v=get(donor,ds[r.integers(len(ds))]);candidate=replace(t,q,v)
   elif u<.75:candidate=replace(t,q,grow(2,bool(r.integers(2))))
   elif u<.90:
    sub=get(t,q);ss=list(paths(sub));candidate=replace(t,q,get(sub,ss[r.integers(len(ss))]))
   elif u<.95:
    sub=get(t,q);v=(OPS[r.integers(4)],sub[1],sub[2]) if isinstance(sub,tuple) else terminal();candidate=replace(t,q,v)
   else:candidate=t
   new.append(candidate if size(candidate)<=30 else t)
  population=new
 v=evaluator(xt)(best);obs=y[te];res=obs-v
 out=dict(D=d,N_train=len(tr),N_test=len(te),R2=r2_score(obs,v),RMSE=mean_squared_error(obs,v)**.5,MAE=mean_absolute_error(obs,v),Mean_Res=res.mean(),SD_Res=res.std(ddof=1),Min_Res=res.min(),Max_Res=res.max(),Nodes=size(best),Training_MSE=best_err,Equation=expr(best),Latex=latex(best),Min_Pred=float(v.min()),Max_Pred=float(v.max()))
 pd.DataFrame([out]).to_csv(output/f'xai_symbolic_summary_{d}.csv',index=False)
 pd.DataFrame(dict(D=d,Group_Row_Index=te,Observed_PCI=obs,Predicted_PCI=v)).to_csv(output/f'xai_symbolic_predictions_{d}.csv',index=False)
 print(out,flush=True)
def run_tree(data, output):
    x=pd.read_csv(data)
    rows=[];preds=[];rules={}
    for d,g in x.groupby('D'):
        g=g.reset_index(drop=True);X=g[['Mr','ALT','ESAL']].to_numpy(float); y=g.PCI.to_numpy(float)
        tr,te=train_test_split(np.arange(len(g)),test_size=.3,random_state=42)
        s=MinMaxScaler().fit(X[tr]);train=s.transform(X[tr]);test=s.transform(X[te])
        cv=GridSearchCV(DecisionTreeRegressor(random_state=42),{'max_depth':[2,3,4,5,6],'min_samples_leaf':[2,3,5,8],'criterion':['squared_error','absolute_error']},scoring='neg_mean_squared_error',cv=5,n_jobs=1)
        cv.fit(train,y[tr]);m=cv.best_estimator_;p=m.predict(test);r=y[te]-p
        rows.append(dict(D=d,N_train=len(tr),N_test=len(te),R2=r2_score(y[te],p),RMSE=mean_squared_error(y[te],p)**.5,MAE=mean_absolute_error(y[te],p),Mean_Res=r.mean(),SD_Res=r.std(ddof=1),Min_Res=r.min(),Max_Res=r.max(),Depth=m.get_depth(),Leaves=m.get_n_leaves(),BestParams=json.dumps(cv.best_params_)))
        preds.extend(dict(D=d,Group_Row_Index=int(i),Observed_PCI=o,Predicted_PCI=v) for i,o,v in zip(te,y[te],p))
        tree=m.tree_; features=['Mr','ALT','ESAL']
        lines=[]
        def walk(i,rule):
            if tree.feature[i]<0: lines.append({'rule':rule,'PCI':float(tree.value[i,0,0]),'n':int(tree.n_node_samples[i])});return
            k=tree.feature[i];th=tree.threshold[i]*(s.data_max_[k]-s.data_min_[k])+s.data_min_[k]
            walk(tree.children_left[i],rule+[f'{features[k]} <= {th:.8f}'])
            walk(tree.children_right[i],rule+[f'{features[k]} > {th:.8f}'])
        walk(0,[]);rules[str(d)]={'branches':lines,'min':s.data_min_.tolist(),'max':s.data_max_.tolist(),'normalized_rules':export_text(m,feature_names=features)}
    pd.DataFrame(rows).to_csv(output/'xai_tree_summary.csv',index=False);pd.DataFrame(preds).to_csv(output/'xai_tree_predictions.csv',index=False)
    (output/'xai_tree_rules.json').write_text(json.dumps(rules,indent=2))
    print(pd.DataFrame(rows).to_string(index=False)); print(json.dumps(rules['1'],indent=2))





def prepare(data, output):
    raw = pd.read_csv(data)
    columns = ['Mr','SN','ALT','ESAL','AGE','D','PCI']
    if 'ESALs' in raw and 'ESAL' not in raw:
        raw = raw.rename(columns={'ESALs':'ESAL'})
    raw = raw[columns].apply(pd.to_numeric, errors='raise')
    assert len(raw)==403 and raw.PCI.eq(100).sum()==3
    assert raw.D.value_counts().to_dict()=={0:312,1:91}
    assert not raw.drop(columns='AGE').isna().any().any()
    d=raw.copy()
    d['AGE']=d.AGE.fillna(10)
    output.mkdir(parents=True,exist_ok=True)
    p=output/'Kinmen_PCI_2026_12_AGE10.csv'
    d.to_csv(p,index=False)
    n=raw.AGE.isna().sum()
    (output/'data_preparation.json').write_text(json.dumps({'Rows':len(d),'PCI100':int(d.PCI.eq(100).sum()),'Age_missing_before_imputation':int(n),'Age_imputation':10,'Predictors':FEATURES},indent=2))
    for name,g in [('combined',d),('type1',d.query('D==0')),('type2',d.query('D==1'))]:
        g.describe().T.to_csv(output/f'descriptive_stats_{name}.csv')
    rs=[]
    for name,g in [('Type 1',d.query('D==0')),('Type 2',d.query('D==1'))]:
        h=raw.loc[g.index].dropna(subset=['AGE'])
        rs.append(dict(Group=name,N=len(g),AgeMissing=int(raw.loc[g.index].AGE.isna().sum()),AGE_ESAL_Pearson=g.AGE.corr(g.ESAL),AGE_ESAL_Spearman=g.AGE.corr(g.ESAL,method='spearman'),CompleteCase_Pearson=h.AGE.corr(h.ESAL),CompleteCase_Spearman=h.AGE.corr(h.ESAL,method='spearman'),SN_ALT_Pearson=g.SN.corr(g.ALT),Max_Age_Per_ESAL=g.groupby('ESAL').AGE.nunique().max()))
    pd.DataFrame(rs).to_csv(output/'redundancy_diagnostics.csv',index=False)
    d[['Mr','SN','ALT','ESAL','AGE','PCI']].corr().to_csv(output/'correlation_pearson.csv')
    d[['Mr','SN','ALT','ESAL','AGE','PCI']].corr(method='spearman').to_csv(output/'correlation_spearman.csv')
    return p,d

def scatter(obs,pred,path):
    fig,ax=plt.subplots(figsize=(5,4.5))
    ax.scatter(obs,pred,s=18,alpha=.75,color='#0f766e')
    low=min(float(np.min(obs)),float(np.min(pred)));hi=max(float(np.max(obs)),float(np.max(pred)))
    ax.plot([low,hi],[low,hi],'k--',lw=1)
    ax.set_xlabel('Observed PCI');ax.set_ylabel('Predicted PCI')
    fig.tight_layout();fig.savefig(path,dpi=300);plt.close(fig)

def run_diagnostics(d,output):
    rows=[]
    for group,g in [('Type 1',d.query('D==0')),('Type 2',d.query('D==1'))]:
        g=g.reset_index(drop=True)
        for label,mod in [('Age only',fit_group_age_only(g,group)),('No Age',fit_group_nonlinear(g,group,use_age=False)),('Additive Age',fit_group_nonlinear(g,group)),('Multiplicative Age',fit_group_nonlinear_age_multiplicative(g,group))]:
            rows.append(dict(Group=group,Model=label,**mod['metrics']))
            stem='baseline_'+label.replace(' ','_').lower()+'_'+group.replace(' ','').lower()
            mod['result_df'].to_csv(output/f'{stem}_results.csv',index=False)
            mod['param_table'].to_csv(output/f'{stem}_parameters.csv',index=False)
            scatter(mod['y'],mod['pred'],output/f'{stem}_fit.png')
    for label,mod in [('Additive Age + D in rho,beta',fit_unified_age_model(d)),('Multiplicative Age + D in rho,beta',fit_unified_age_multiplicative_model(d))]:
        rows.append(dict(Group='Unified',Model=label,**mod['metrics']))
        stem='baseline_unified_'+label.split()[0].lower()
        mod['result_df'].to_csv(output/f'{stem}_results.csv',index=False)
        mod['param_table'].to_csv(output/f'{stem}_parameters.csv',index=False)
        scatter(mod['y'],mod['pred'],output/f'{stem}_fit.png')
    pd.DataFrame(rows).to_csv(output/'baseline_age_summary.csv',index=False)

    t=d.query('D==1').reset_index(drop=True)
    rs=[]
    for name,fit in [('Exclude PCI100',t.query('PCI!=100')),('Include PCI100',t)]:
        pars=fit_group_nonlinear(fit,'Type 2',use_age=False)['params']
        for label,h in [('Common 88',t.query('PCI!=100')),('All 91',t),('PCI100 only',t.query('PCI==100'))]:
            o=h.PCI.to_numpy(float);v=pci_eq1_no_age(tuple(h[FEATURES].to_numpy(float).T),*pars)
            rs.append(dict(Fit=name,Evaluation=label,N=len(h),RMSE=mean_squared_error(o,v)**.5,MAE=mean_absolute_error(o,v),Mean_pred=v.mean(),R2=r2_score(o,v) if np.ptp(o)>0 else np.nan))
    pd.DataFrame(rs).to_csv(output/'PCI100_sensitivity.csv',index=False)

def summarize(m):
    return m.groupby(['Target_train_n','Family','Method']).agg(N=('Seed','size'),R2_mean=('R2','mean'),R2_SD=('R2','std'),R2_max=('R2','max'),R2_above_085=('R2',lambda q:(q>.85).sum()),RMSE_mean=('RMSE','mean'),MAE_mean=('MAE','mean')).reset_index()

def run_baseline_holdouts(d,output,seed0,repeats,ns):
    t=d.query('D==1').reset_index(drop=True)
    rows=[];pred=[];membership=[]
    for n in ns:
        for seed in range(seed0,seed0+repeats):
            ti,tt=train_test_split(np.arange(len(t)),test_size=.3,random_state=seed)
            ti=ti[:n]
            x=t.iloc[ti][FEATURES].to_numpy(float);y=t.iloc[ti].PCI.to_numpy(float)
            z=t.iloc[tt][FEATURES].to_numpy(float);obs=t.iloc[tt].PCI.to_numpy(float)
            par=original_fit(x,y);v=original_law(tuple(z.T),*par)
            rows.append(dict(Seed=seed,Target_train_n=n,Family='Original_nonlinear',Method='Direct',**score(obs,v)))
            pred.extend(dict(Seed=seed,Target_train_n=n,Target_Group_Row_Index=int(j),Observed_PCI=o,Predicted_PCI=q) for j,o,q in zip(tt,obs,v))
            membership.extend(dict(Seed=seed,Target_train_n=n,Target_Group_Row_Index=int(j),Role=role) for ids,role in [(ti,'Train'),(tt,'Test')] for j in ids)
    pd.DataFrame(rows).to_csv(output/'original_baseline_runs.csv',index=False)
    pd.DataFrame(pred).to_csv(output/'original_baseline_predictions.csv',index=False)
    pd.DataFrame(membership).to_csv(output/'split_membership.csv',index=False)

def run_ensemble_sweep(data,output,seed0,repeats,ns):
    metrics=[];pred=[]
    for n in ns:
        folder=output/f'ensemble_n{n}'
        for seed in range(seed0,seed0+repeats):
            run_seed(data,seed,folder,n)
            metrics.append(pd.read_csv(folder/f'metrics_{seed}.csv'))
            pred.append(pd.read_csv(folder/f'predictions_{seed}.csv'))
    pd.concat(metrics,ignore_index=True).to_csv(output/'all_ensemble_runs.csv',index=False)
    pd.concat(pred,ignore_index=True).to_csv(output/'all_ensemble_predictions.csv',index=False)

def report(output):
    paths=[output/'original_baseline_runs.csv',output/'MLP_runs.csv',output/'all_ensemble_runs.csv']
    data=pd.concat([pd.read_csv(p) for p in paths if p.exists()],ignore_index=True)

    s=summarize(data);s.to_csv(output/'all_model_summary.csv',index=False)
    keep=s[(s.Family.isin(['Original_nonlinear','Compact_MLP']))|((s.Family=='Structured_ResNet_ensemble')&(s.Method=='Transfer'))]
    keep.to_csv(output/'main_model_comparison.csv',index=False)
    ctrl=s.loc[~s.index.isin(keep.index)];ctrl.to_csv(output/'supplementary_model_comparison.csv',index=False)
    p=output/'all_ensemble_runs.csv'
    if p.exists():
        runs=pd.read_csv(p)
        q=runs[runs.Family=='Structured_ResNet_ensemble'].pivot(index=['Target_train_n','Seed'],columns='Method',values='R2').reset_index()
        q['Transfer_gain_vs_direct']=q.Transfer-q.Direct
        q['Transfer_gain_vs_matched']=q.Transfer-q.Direct_matched_to_transfer
        q.to_csv(output/'paired_transfer_gains.csv',index=False)
    for file in ['MLP_predictions.csv','all_ensemble_predictions.csv']:
        p=output/file
        if p.exists() and (output/'original_baseline_predictions.csv').exists():
            ref=pd.read_csv(output/'original_baseline_predictions.csv')
            cur=pd.read_csv(p)
            cols=['Target_train_n','Seed','Target_Group_Row_Index','Observed_PCI']
            ref=ref[cols].drop_duplicates().sort_values(cols).reset_index(drop=True)
            cur=cur[cols].drop_duplicates().sort_values(cols).reset_index(drop=True)
            pd.testing.assert_frame_equal(ref,cur,check_dtype=False)
    fig,ax=plt.subplots(figsize=(7.2,4.4))
    for fam,label,marker,color in [('Original_nonlinear','Original deterioration model','o','#a16207'),('Compact_MLP','Compact MLP','s','#64748b'),('Structured_ResNet_ensemble','Ensemble transfer learning','^','#0f766e')]:
        q=keep[keep.Family.eq(fam)].sort_values('Target_train_n')
        if len(q):ax.plot(q.Target_train_n,q.R2_mean,marker=marker,color=color,label=label)
    ax.set_xlabel('Target training observations');ax.set_ylabel('Mean test $R^2$');ax.set_xticks(sorted(keep.Target_train_n.unique()));ax.legend(frameon=False);ax.grid(alpha=.2)
    fig.tight_layout();fig.savefig(output/'model_comparison.png',dpi=300);plt.close(fig)
    print(keep.round(4).to_string(index=False))

def main():
    p=argparse.ArgumentParser(description='IJPE R3 integrated analysis')
    default=Path(__file__).with_name('Kinmen_PCI_2026_12.csv')
    if not default.exists():default=Path(__file__).with_name('Kinmen_PCI_2026_12_AGE10.csv')
    p.add_argument('--data',type=Path,default=default)
    p.add_argument('--out',type=Path,default=Path(__file__).parent/'R3_results')
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--repeats',type=int,default=30)
    p.add_argument('--target-n',type=int,nargs='+',default=[20,40,63])
    p.add_argument('--stage',choices=['all','diagnostics','baseline','mlp','ensemble','xai','tree','symbolic','compare'],default='all')
    args=p.parse_args()
    if args.repeats<1 or not all(6<=n<=63 for n in args.target_n):p.error('Invalid repeats or target sample size')
    output=args.out.resolve()
    prepared,d=prepare(args.data,output)
    stage=args.stage
    if stage in ['all','diagnostics']:run_diagnostics(d,output)
    if stage in ['all','baseline']:run_baseline_holdouts(d,output,args.seed,args.repeats,args.target_n)
    if stage in ['all','mlp']:run_mlp(prepared,output,args.seed,args.repeats,args.target_n)
    if stage in ['all','ensemble']:run_ensemble_sweep(prepared,output,args.seed,args.repeats,args.target_n)
    if stage in ['all','xai','tree']:run_tree(prepared,output)
    if stage in ['all','xai','symbolic']:
        for d in (0,1):run_symbolic(prepared,output,d)
    if stage in ['all','compare','baseline','mlp','ensemble']:report(output)

if __name__=='__main__':
    main()
