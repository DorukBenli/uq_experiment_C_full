import numpy as np
from consensus import score
from scores import allocation
ids=['a','b','c']
z=score([.6,.3,.1],[.2,.3,.5],ids)
assert abs(z['consensus']-.6)<1e-12 and abs(z['peer_risk']-.8)<1e-12
assert abs(z['pooled_risk']-.6)<1e-12 and z['disagreement']==1
z=score([1.,0.,0.],[1.,0.,0.],ids)
assert z['consensus']==z['JS']==z['H']==0
w=allocation(np.array([1.,1.,0.]),[np.array([0,1,2])])
assert np.allclose(w,[.75,.75,0])
print('score and allocation tests passed')

assert np.allclose(allocation(np.ones(3),[np.arange(3)]),.5)
perm=np.array([2,0,1]); assert np.allclose(allocation(np.array([1.,1.,0.])[perm],[np.arange(3)])[np.argsort(perm)],w)
print('tie invariance tests passed')
