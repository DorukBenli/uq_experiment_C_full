"""Leakage and fit checks on generated fixtures; no outcome access."""
import numpy as np, pandas as pd
from core import SCALAR_SIGNALS
from allocation import selftest
from probes import kernel,solve,crossfit
rng=np.random.default_rng(555)
x=rng.normal(size=(30,11));y=rng.normal(size=30)
a=np.arange(19);b=np.arange(19,30)
u=x-x[a].mean(0);u=u/np.sqrt((u[a]**2).sum()/len(a))
reference=u[b]@np.linalg.solve(u[a].T@u[a]+np.eye(x.shape[1]),u[a].T@(y[a]-y[a].mean()))+y[a].mean()
np.testing.assert_allclose(reference,solve(kernel(x@x.T,a,b),y[a]),atol=1e-12)
recs=[dict(id=str(i),topic_id=str(i//6),request='toy item '+str(i),q1='day',q2='type',a1='winter',options=[{'id':'x','text':'a'},{'id':'y','text':'b'}]) for i in range(30)]
df=pd.DataFrame({k:rng.normal(size=30) for k in SCALAR_SIGNALS})
for k in ['id','topic_id']:df[k]=[r[k] for r in recs]
for k in ['D_U','T_U','D_E']:df[k]=rng.integers(0,2,30)
v=crossfit(df,recs,x,x)
for k in ['D_U','T_U','D_E']:df.loc[:5,k]=1-df.loc[:5,k]
w=crossfit(df,recs,x,x)
for k in v:np.testing.assert_allclose(v[k][:6],w[k][:6],atol=1e-12)
print('Centered kernels, intercept and target leakage checks passed.')
selftest()
