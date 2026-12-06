import json, numpy as np, sys
R=json.load(open('results/streams/cma_bestfit_20261205/summary.json'))
z=np.load('results/gpu/score_inputs.npz'); D={k[2:]:z[k] for k in z.files if k.startswith('D_')}
k=D['pk'].size; na=D['pmra_k'].size
print('pk',D['pk'],'pmra_k',D['pmra_k'],'pmdec_k',D['pmdec_k'])
print('pmra W',D['pmra_W'],'pmdec W',D['pmdec_W'])
for q in ('pmra','pmdec'):
    C=D[q+'_C']; s=np.sqrt(np.diag(C)); print(q,'data',np.round(D[q],3),'sd',np.round(s,3)); print(' corr\n',np.round(C/np.outer(s,s),2))
print('sky_c',np.round(D['sky_c'],3),np.round(D['sky_ce'],3)); print('sky_s',np.round(D['sky_s'],3),np.round(D['sky_se'],3))
def contrib(m,e):
    m=np.array(m,float); e=np.array(e,float); out=[]
    for sl,q in ((slice(0,k),'sky_c'),(slice(k,2*k),'sky_s')):
        out.append(((D[q]-m[sl])**2/(D[q+'e']**2+e[sl]**2), (D[q]-m[sl])/np.sqrt(D[q+'e']**2+e[sl]**2), e[sl]/D[q+'e']))
    for sl,q in ((slice(2*k,2*k+na),'pmra'),(slice(2*k+na,None),'pmdec')):
        r=D[q]-m[sl]; C=D[q+'_C']+np.diag(e[sl]**2); L=np.linalg.cholesky(C); w=np.linalg.solve(L,r)
        # diagonal "contribution": r_i * (C^-1 r)_i  sums to total
        ci=r*np.linalg.solve(C,r); out.append((ci, r/np.sqrt(np.diag(C)), e[sl]/np.sqrt(np.diag(D[q+'_C']))))
    return out
names=['c','s','pmra','pmdec']
for r in R:
    o=contrib(r['m'],r['e']); tot=sum(x[0].sum() for x in o)
    print(f"\n== {r['law']} {r['point']} chi2 {r['chi2']:.2f} recomputed {tot:.2f}  params {np.round(r['params'],3) if not isinstance(r['params'],dict) else {a:round(b,3) for a,b in r['params'].items()}}")
    for n,(c,z_,er) in zip(names,o):
        print(f" {n:6s} sum {c.sum():6.2f} | contrib {np.round(c,1)}\n        z {np.round(z_,2)}\n        e_mod/e_dat {np.round(er,2)}")
