# along-stream counts of model particles entering the sky fits vs data stream counts per window
import sys, numpy as np
sys.path[:0]=['src']
import jax; jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
from ocen_stream import jaxscore as JS
si=JS.load('results/gpu/score_inputs.npz'); z0=np.load('results/gpu/score_inputs.npz')
S=si['sky']; keep=si['keep']
a0=np.asarray(S['a0']); a1=np.asarray(S['a1']); r=np.asarray(S['r']); pk=np.asarray(S['pk'])
print('windows a0',a0,'\n a1',a1,'\n data stream rate r (per deg?)',np.round(r,1),'\n drop',z0['sky_drop'])
print('win_hw at pk', np.round(np.interp(pk, z0['G'], z0['win_hw']),2))
bank={k:jnp.asarray(v) for k,v in JS.make_bank(179200,8,7).items()}
base='results/streams/cma_bestfit_20261205/'
files=dict(fardal_cma=base+'fardal_cma.npz',chen_cma=base+'chen_cma.npz',fardal_main=base+'fardal_main_best.npz',chen_main=base+'chen_main_best.npz')
for name,f in files.items():
    z=np.load(f); obs={k:jnp.asarray(z[k]) for k in ('l','b','pmra','pmdec')}
    P=JS.particles(obs,jnp.asarray(z['chi']),jnp.asarray(z['age']),si,bank)
    u=np.asarray(P['u']); sel=np.asarray(P['sel']); m=sel&np.asarray(P['m_pmra'])&np.asarray(P['m_pmdec']); iw=np.asarray(P['inwin']); v=np.asarray(P['v'])
    nall=np.array([np.sum(sel&(u>=a)&(u<b)) for a,b in zip(a0,a1)])
    nin=np.array([np.sum(m&iw&(u>=a)&(u<b)) for a,b in zip(a0,a1)])
    print(f"\n{name}: n_sel {sel.sum()}  phi1<-3: {np.sum(sel&(u<-3))}  phi1>25: {np.sum(sel&(u>25))}")
    print('  sel in window phi1-range', nall)
    print('  +PM masks & |v|<hw    ', nin, ' frac in', np.round(nin/np.maximum(nall,1),2))
    rel=nin/nin[keep].sum(); reld=r/r[keep].sum()
    print('  model share per window', np.round(rel,3)); print('  data  share r          ', np.round(reld,3))
