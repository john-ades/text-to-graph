"""Fit one registered probe, fold normalization into the saved weights, and score proposals."""
import json
from collections import Counter
from pathlib import Path
from time import perf_counter_ns

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

root=Path("build/tiny-link-verifier")
rows=json.loads((root/"proposals.json").read_text())
cases={c["id"]:c for c in json.loads((root/"labels.json").read_text())}
X=np.load(root/"features.npy")
assert len(rows)==len(X) and np.isfinite(X).all()
for i,r in enumerate(rows):
    c=cases[r["id"]]
    r.update(split=c["split"],group=c["group"],source=c["source"],same=c["pairs"][r["j"]]["same"])
fit=np.array([r["split"]=="train" and r["aligned"] for r in rows])
y=np.array([r["same"] for r in rows],dtype=float)
xf, yf=X[fit].astype(float),y[fit]
frows=[r for r in rows if r["split"]=="train" and r["aligned"]]
# Each domain and class has equal weight. Within each stratum, each source
# gets equal weight independently of how many mention pairs it has.
counts=Counter((r["group"],r["same"],r["source"]) for r in frows)
sources=Counter((k[0],k[1]) for k in counts)
weights=np.array([1/(4*sources[(r["group"],r["same"])]*counts[(r["group"],r["same"],r["source"])]) for r in frows])
assert np.isclose(weights.sum(),1)
center=weights @ xf
scale=np.maximum(np.sqrt(weights @ ((xf-center)**2)),0.05)
z=(xf-center)/scale
def objective(theta):
    w,b=theta[:-1],theta[-1]
    logits=z@w+b
    errors=weights*(expit(logits)-yf)
    loss=weights@(np.logaddexp(0.,logits)-yf*logits)+0.05*(w@w)
    return loss,np.r_[z.T@errors+0.1*w,errors.sum()]
sol=minimize(objective,np.zeros(z.shape[1]+1),jac=True,method="L-BFGS-B",options={"maxiter":350,"ftol":1e-11})
assert sol.success,sol.message
w=np.asarray(sol.x[:-1]/scale,dtype=np.float32)
b=np.float32(sol.x[-1]-center@(sol.x[:-1]/scale))
np.savez(root/"head.npz",weight=w,bias=b)
# Use exactly the same single-vector scoring path as a streaming inference call.
scores=np.array([float(expit(v@w+b)) for v in X])
assert np.allclose(scores,expit(((X-center)/scale)@sol.x[:-1]+sol.x[-1]),atol=2e-5)
native=np.array([r["score"] if r["score"] is not None else -np.inf for r in rows])
proposed=np.array([r["proposed"] and r["aligned"] for r in rows])
cal=np.array([r["split"]=="cal" for r in rows])
def threshold(values):
    wrong=values[cal & proposed & (y==0) & np.isfinite(values)]
    return float(wrong.max()) if wrong.size else None
cuts={"native":threshold(native),"head":threshold(scores)}
def pass_cut(values,cut):
    return np.zeros(len(values),dtype=bool) if cut is None else values>cut
decisions={
    "maverick":proposed,
    "native":proposed & pass_cut(native,cuts["native"]),
    "head":proposed & pass_cut(scores,cuts["head"]),
    "head_0.5":proposed & (scores>=0.5),
}
def metrics(mask,accept):
    good=mask & (y==1)
    bad=mask & (y==0)
    correct=int((accept & good).sum())
    wrong=int((accept & bad).sum())
    possible=int((proposed & good).sum())
    return dict(supported=correct,wrong=wrong,accepted=correct+wrong,
                deferred=int((mask & proposed & ~accept).sum()),retained=correct/possible if possible else None,
                precision=correct/(correct+wrong) if correct+wrong else None,
                labeled_positive=int(good.sum()),labeled_negative=int(bad.sum()))
groups={}
for s,g in sorted({(r["split"],r["group"]) for r in rows}):
    mask=np.array([r["split"]==s and r["group"]==g for r in rows])
    groups[s+"/"+g]={arm:metrics(mask,accepted) for arm,accepted in decisions.items()}
for s in ("train","cal","test","history"):
    mask=np.array([r["split"]==s for r in rows])
    groups[s]={arm:metrics(mask,accepted) for arm,accepted in decisions.items()}
for i,r in enumerate(rows):
    r["head_score"]=float(scores[i])
    r["accept"]={name:bool(val[i]) for name,val in decisions.items()}
(root/"decisions.json").write_text(json.dumps(rows,indent=2)+"\n")
# Scoring cost only, for a ready pair vector. This deliberately excludes the
# existing encoder pass, span pooling, offset mapping, and database work.
samples=[]
for _ in range(5):
    for v in X:
        t=perf_counter_ns()
        float(expit(v@w+b))
        samples.append((perf_counter_ns()-t)/1000)
summary=dict(thresholds=cuts,groups=groups,parameters=len(w)+1,weight_bytes=w.nbytes+b.nbytes,
             saved_bytes=(root/"head.npz").stat().st_size,feature_dimensions=len(w),
             fit_pairs=int(fit.sum()),duration_microseconds={"median_scoring_only":float(np.median(samples)),
             "p95_scoring_only":float(np.percentile(samples,95))},solver_iterations=int(sol.nit))
(root/"results.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n")
for key in ["cal","history/prior-focal","history/prior-matched","test/fresh-matched","test/natural"]:
    print(key,{a:(v["supported"],v["wrong"]) for a,v in groups[key].items()})
print("parameters",len(w)+1,"thresholds",cuts,summary["duration_microseconds"])
