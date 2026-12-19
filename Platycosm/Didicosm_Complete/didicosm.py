"""Didicosm lattice: symmetry audit, SVD transport, continuous determinant phases.
Run python didicosm.py; see README.md for conventions and interpretation.
Only numpy/scipy/matplotlib required. All phases are in radians.
"""
from pathlib import Path
import argparse, csv, json, itertools, time
import numpy as np
from scipy.optimize import differential_evolution
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
PI=np.pi
DEFAULT=(1,1,1,1,1,1,.5,1) # tx,Tx,ty,Ty,tz,Tz,txy,M
RY=np.array([-1,1,-1]); TY=PI*np.array([1,1,0])
RZ=np.array([-1,-1,1]); TZ=PI*np.array([0,1,1])
UY=np.eye(8)[[5,4,7,6,1,0,3,2]]
UZ=np.eye(8)[[2,3,0,1,6,7,4,5]]
def adj(x): return x.swapaxes(-1,-2).conj()
def sy(k): return np.asarray(k)*RY+TY
def sz(k): return np.asarray(k)*RZ+TZ
def syi(k): return (np.asarray(k)-TY)*RY
def szi(k): return (np.asarray(k)-TZ)*RZ

def hamiltonian(k,params=DEFAULT):
    """Vectorized, identical orbital ordering and hopping signs to CZ_didicosm.py."""
    k=np.asarray(k); x,y,z=np.moveaxis(k,-1,0)
    tx,Tx,ty,Ty,tz,Tz,txy,M=params
    xp=Tx*np.exp(1j*x); yp=Ty*np.exp(1j*y); zp=Tz*np.exp(-1j*z)
    H=np.zeros(k.shape[:-1]+(8,8),complex)
    H[...,np.arange(8),np.arange(8)]=M*np.array([1,-1,1,-1,-1,1,-1,1])
    for b,sign in [(0,1),(4,-1)]:
        for i,j,v in [(0,1,tx+sign*xp.conj()),(2,3,tx+sign*xp),
                      (0,3,ty+yp),(1,2,ty-yp),(0,2,txy),(1,3,txy)]:
            H[...,b+i,b+j]=v;H[...,b+j,b+i]=np.conj(v)
    for i in range(4):
        v=tz+(-1 if i<2 else 1)*zp
        H[...,i,i+4]=v;H[...,i+4,i]=v.conj()
    return H

def symmetry_audit(params):
    rng=np.random.default_rng(42);k=rng.uniform(-3*PI,3*PI,(101,3));H=hamiltonian(k,params)
    err=lambda a:float(np.max(np.linalg.norm(a,axis=(-2,-1))))
    out={'hermiticity':err(H-adj(H))}
    for name,g,U in [('sy',sy,UY),('sz',sz,UZ)]:
        out[name+'_covariance']=err(hamiltonian(g(k),params)-U@H@adj(U))
        out[name+'_unitarity']=err(adj(U)@U-np.eye(8))
        # Demonstrate that fractional half-translations must be converted to pi.
        R,t=(RY,TY) if name=='sy' else (RZ,TZ)
        out[name+'_wrong_units_residual']=err(hamiltonian(k*R+t/(2*PI),params)-U@H@adj(U))
    out['representation_commutator']=err(UY@UZ-UZ@UY)
    out['Uy_square']=err(UY@UY-np.eye(8));out['Uz_square']=err(UZ@UZ-np.eye(8))
    out['sy_squared_translation']=float(np.max(abs(sy(sy(k))-k-[0,2*PI,0])))
    out['sz_squared_translation']=float(np.max(abs(sz(sz(k))-k-[0,0,2*PI])))
    out['sy_sz_squared_translation']=float(np.max(abs(sy(sz(sy(sz(k))))-k-[2*PI,0,0])))
    # Exact affine relators behind Eq.39: a b^2 a^-1 b^2 = identity.
    out['relator_yzz']=float(np.max(abs(sy(sz(sz(syi(sz(sz(k))))))-k)))
    out['relator_zyy']=float(np.max(abs(sz(sy(sy(szi(sy(sy(k))))))-k)))
    for a in range(3):
        shift=np.eye(3)[a]*2*PI
        out[f'periodicity_{a}']=err(hamiltonian(k+shift,params)-H)
    required=[v for key,v in out.items() if 'wrong_units' not in key]
    if max(required)>1e-10:raise ValueError('Symmetry convention failed: '+str(out))
    return out

def gap_search(params,r,seed=12):
    def gap(k):
        e=np.linalg.eigvalsh(hamiltonian(k,params));return float(e[r]-e[r-1])
    res=differential_evolution(gap,[(-PI,PI)]*3,seed=seed,popsize=12,maxiter=200,tol=1e-9,polish=True)
    return {'nocc':r,'gap':float(res.fun),'k':res.x.tolist(),'seed':seed,
            'meaning':'Numerical minimum search, not a proof of a positive global gap.'}

def index(k,lower,n,size):
    k=np.asarray(k);q=(k/PI-lower)*n;idx=np.rint(q).astype(int)
    if np.max(abs(q-idx))>1e-7 or idx.min()<0 or idx.max()>=size:
        raise ValueError('Off-grid/out-of-box momentum; never clamp or wrap')
    return tuple(np.moveaxis(idx,-1,0))

def align(a,b):
    l,s,rh=np.linalg.svd(adj(a)@b)
    if s.min()<1e-9:raise ValueError('Singular transport overlap: refine or check gap')
    return b@adj(rh)@adj(l)

def smooth(raw):
    V=raw.copy();N=len(V)
    for i in range(1,N):V[i,0,0]=align(V[i-1,0,0],raw[i,0,0])
    for j in range(1,N):V[:,j,0]=align(V[:,j-1,0],raw[:,j,0])
    for k in range(1,N):V[:,:,k]=align(V[:,:,k-1],raw[:,:,k])
    return V

def frame_diagnostics(V,raw):
    out={};r=V.shape[-1]
    for a,name in enumerate('xyz'):
        p=np.take(V,range(V.shape[a]-1),axis=a);q=np.take(V,range(1,V.shape[a]),axis=a)
        out['frame_'+name]=float(np.max(np.linalg.norm(q-p,axis=(-2,-1))))
        out['overlap_'+name]=float(np.min(np.linalg.svd(adj(p)@q,compute_uv=False)))
    # Slice by slice avoids huge temporary projector arrays.
    out['orthonormality']=max(float(np.max(abs(adj(v)@v-np.eye(r)))) for v in V)
    out['projector_error']=max(float(np.max(abs(v@adj(v)-u@adj(u)))) for v,u in zip(V,raw))
    return out

def lift(z,reverse=False):
    """Continuous lift plus EVERY-edge checks. Residual is NOT reduced mod 2pi."""
    p=np.angle(z)
    for a in ([2,1,0] if reverse else [0,1,2]):p=np.unwrap(p,axis=a)
    # Fix one branch at the origin of this array.
    p-=2*PI*np.rint((p[0,0,0]-np.angle(z[0,0,0]))/(2*PI))
    residual=0.;step=0.
    for a in range(3):
        lo=np.take(z,range(z.shape[a]-1),axis=a);hi=np.take(z,range(1,z.shape[a]),axis=a)
        delta=np.angle(hi*lo.conj())
        residual=max(residual,float(np.max(abs(np.diff(p,axis=a)-delta))))
        step=max(step,float(np.max(abs(delta))))
    return p,{'residual':residual,'max_increment':step}

def sewing(V,n,g_inv,U):
    """Phase box [-pi,2pi]^3; its inverse images lie inside frame box [-2pi,2pi]^3."""
    a=np.linspace(-PI,2*PI,3*n+1);N=len(a);z=np.empty((N,N,N),complex);error=0.
    yy,zz=np.meshgrid(a,a,indexing='ij')
    for i,x in enumerate(a):
        k=np.stack([np.full_like(yy,x),yy,zz],axis=-1)
        A=V[index(k,-2,n,len(V))];B=V[index(g_inv(k),-2,n,len(V))]
        C=adj(A)@U@B
        error=max(error,float(np.max(np.linalg.norm(adj(C)@C-np.eye(V.shape[-1]),axis=(-2,-1)))))
        sign,logabs=np.linalg.slogdet(C)
        if np.max(abs(logabs))>1e-7:raise ValueError('Sewing determinant not unit modulus')
        z[i]=sign
    if error>1e-7:raise ValueError('Nonunitary sewing: wrong symmetry or occupied subspace')
    p,d=lift(z);other,_=lift(z,True)
    d.update(unitarity=error,path_order_error=float(np.max(abs(p-other))))
    return z,p,d

def terms(k,a,b,ai,bi):
    # Equation (39a); swap y,z for (39b). a,b here denote phase names.
    ga=sy if a=='y' else sz;gb=sz if b=='z' else sy
    return [(a,+1,k),(b,+1,ai(k)),(b,+1,bi(ai(k))),
            (a,-1,gb(gb(k))),(b,+1,gb(gb(k))),(b,+1,gb(k))]

def invariants(phases,n,basepoints):
    records=[];detail=[]
    for k in basepoints:
        vals=[]
        for num,(a,b,ai,bi) in enumerate([('y','z',syi,szi),('z','y',szi,syi)],1):
            total=0.
            for t,(name,sign,q) in enumerate(terms(k,a,b,ai,bi),1):
                value=float(phases[name][index(q,-1,n,len(phases[name]))]);total+=sign*value
                detail.append(dict(n=n,base=str(np.asarray(k)/PI),invariant=num,term=t,
                                   symmetry=name,coefficient=sign,kx=q[0],ky=q[1],kz=q[2],
                                   phase_radians=value,phase_cycles=value/(2*PI)))
            v=total/(2*PI);nearest=int(np.rint(v));error=abs(v-nearest)
            if error>1e-7:raise ValueError('Noninteger relator; refusing to round: '+str(v))
            vals.append(nearest%4)
            records.append(dict(base=(np.asarray(k)/PI).tolist(),invariant=num,raw=v,integer=nearest,residual=error,mod4=nearest%4))
        if len(records)>2 and vals!=[records[0]['mod4'],records[1]['mod4']]:raise ValueError('Base-point-dependent invariant')
    return records,detail

def write_csv(path,rows):
    if not rows:return
    with open(path,'w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)

def run_mesh(n,params,r,out):
    if n<2 or n%2:raise ValueError('Use positive even divisions per pi')
    axis=np.linspace(-2*PI,2*PI,4*n+1);N=len(axis)
    Vraw=np.empty((N,N,N,8,r),complex);emin=np.full(8,np.inf);emax=-emin.copy();gap=np.inf
    yy,zz=np.meshgrid(axis,axis,indexing='ij')
    # Diagonalize in x slices: no full-grid 8x8 Hamiltonian allocation.
    for i,x in enumerate(axis):
        K=np.stack([np.full_like(yy,x),yy,zz],axis=-1)
        e,u=np.linalg.eigh(hamiltonian(K,params));Vraw[i]=u[...,:r]
        gap=min(gap,float(np.min(e[...,r]-e[...,r-1])))
        emin=np.minimum(emin,e.min(axis=(0,1)));emax=np.maximum(emax,e.max(axis=(0,1)))
    if gap<1e-7:raise ValueError('Occupied gap closes on mesh')
    V=smooth(Vraw);d=frame_diagnostics(V,Vraw)
    # Verify invariance to independent random raw U(r) gauges on a small prefix grid.
    if n==4:
        small=Vraw[:5,:5,:5];rng=np.random.default_rng(88)
        z=rng.normal(size=small.shape[:-2]+(r,r))+1j*rng.normal(size=small.shape[:-2]+(r,r))
        q,_=np.linalg.qr(z);va=smooth(small);vb=smooth(small@q)
        d['random_gauge_check']=float(np.max(abs(vb-va@(adj(va[0,0,0])@vb[0,0,0]))))
    else:d['random_gauge_check']=None
    # Save a demanding transverse cut at the far z boundary.
    cutraw=Vraw[:,N//2,-1,0,0].copy();cut=V[:,N//2,-1,0,0].copy();del Vraw
    phases={};zs={};diag={}
    for name,inv,U in [('y',syi,UY),('z',szi,UZ)]:
        zs[name],phases[name],diag[name]=sewing(V,n,inv,U)
    del V
    valid=max(diag[a]['residual'] for a in 'yz')<1e-7 and max(diag[a]['path_order_error'] for a in 'yz')<1e-7
    bases=[np.array([x,0.,0.])*PI for x in (0.,.5,1.)] # all relator arguments fit the declared phase box
    rec,detail=invariants(phases,n,bases) if valid else ([],[])
    # Smooth nonperiodic gauge test: V' = V exp(i chi/r), det gauge = exp(i chi).
    # Sewing transformation is exact, so no second eigendecomposition is necessary.
    paxis=np.linspace(-PI,2*PI,3*n+1);K=np.stack(np.meshgrid(paxis,paxis,paxis,indexing='ij'),axis=-1)
    chi=lambda k:.35*k[...,0]**2+.23*k[...,1]*k[...,2]+.4*k[...,2]
    stress={};stressdiag={};stress_z={};comparison=[]
    for name,inv in [('y',syi),('z',szi)]:
        shift=chi(inv(K))-chi(K);stress_z[name]=zs[name]*np.exp(1j*shift)
        stress[name],stressdiag[name]=lift(stress_z[name])
        expected=phases[name]+shift
        offset=2*PI*np.rint((stress[name][0,0,0]-expected[0,0,0])/(2*PI))
        comparison.append(float(np.max(abs(stress[name]-expected-offset))))
    stressvalid=max(stressdiag[a]['residual'] for a in 'yz')<1e-7 and max(comparison)<1e-7
    stressrec,stressdetail=invariants(stress,n,bases) if stressvalid else ([],[])
    if rec and stressrec and [a['mod4'] for a in rec]!=[a['mod4'] for a in stressrec]:raise ValueError('Gauge changed invariant')
    row=dict(n=n,frame_points=N,h=PI/n,gap_sampled=gap,indirect_gap=float(emin[r]-emax[r-1]),**d,
             phase_y_residual=diag['y']['residual'],phase_z_residual=diag['z']['residual'],
             phase_max_increment=max(diag[a]['max_increment'] for a in 'yz'),
             sewing_error=max(diag[a]['unitarity'] for a in 'yz'),
             phase_path_order_error=max(diag[a]['path_order_error'] for a in 'yz'),
             stress_residual=max(stressdiag[a]['residual'] for a in 'yz'),stress_exact_lift_error=max(comparison),
             lift_valid=valid,stress_lift_valid=stressvalid,
             nu1=rec[0]['mod4'] if rec else None,nu2=rec[1]['mod4'] if rec else None)
    write_csv(out/f'phase_terms_n{n}.csv',detail);write_csv(out/f'stress_phase_terms_n{n}.csv',stressdetail)
    (out/f'invariants_n{n}.json').write_text(json.dumps({'svd_gauge':rec,'smooth_gauge_stress':stressrec,'phase_diagnostics':diag},indent=2))
    # Store phase fields and diagnostic cuts, not bulky full frame arrays.
    np.savez_compressed(out/f'fields_n{n}.npz',phase_axis=paxis,phi_y=phases['y'],phi_z=phases['z'],
        stress_y=stress['y'],stress_z=stress['z'],wrapped_stress_y=np.angle(stress_z['y']),
        frame_axis=axis,raw_cut=cutraw,fixed_cut=cut)
    return row

def plots(out,rows):
    h=np.array([a['h'] for a in rows]);fig,ax=plt.subplots(1,2,figsize=(12,4),layout='constrained')
    for name in 'xyz':ax[0].loglog(h,[a['frame_'+name] for a in rows],'o-',label=name+(' transverse' if name!='z' else ' transport'))
    ax[0].loglog(h,h,'k--',label='reference h');ax[0].legend();ax[0].set(xlabel='h = pi/n',ylabel='Maximum frame difference',title='All interior edges of frame box')
    data=np.load(out/f"fields_n{rows[-1]['n']}.npz");k=data['frame_axis']/PI
    ax[1].plot(k,data['raw_cut'].real,label='raw');ax[1].plot(k,data['fixed_cut'].real,label='SVD');ax[1].legend()
    ax[1].set(xlabel='kx/pi (ky=0, kz=2pi)',ylabel='Re V[0,0]',title='Transverse wavefunction cut')
    fig.savefig(out/'gauge_convergence.png',dpi=160);plt.close(fig)
    n=rows[-1]['n'];p=data['phase_axis']/PI
    fig,ax=plt.subplots(1,2,figsize=(12,4),layout='constrained')
    ax[0].plot(p,data['wrapped_stress_y'][:,n,n],label='principal Arg')
    ax[0].plot(p,data['stress_y'][:,n,n],label='continuous lift');ax[0].legend()
    ax[0].set(xlabel='kx/pi (ky=kz=0)',ylabel='radians',title='Same symmetry phase after smooth gauge change')
    im=ax[1].imshow(data['stress_y'][:,:,n].T,origin='lower',extent=[-1,2,-1,2],aspect='equal',cmap='viridis')
    ax[1].set(xlabel='kx/pi',ylabel='ky/pi',title='Lift across neighboring paths (kz=0)');fig.colorbar(im,ax=ax[1],label='radians')
    fig.savefig(out/'continuous_phase.png',dpi=160);plt.close(fig)

def phase_value_convergence(out,meshes):
    """Compare the exact same relator evaluation points across resolutions.
    Remove only ONE global 2pi offset per generator, using the phase-box origin.
    """
    rows=[]
    for old,new in zip(meshes[:-1],meshes[1:]):
        A=np.load(out/f'fields_n{old}.npz');B=np.load(out/f'fields_n{new}.npz')
        offsets={g:2*PI*np.rint((B['phi_'+g][0,0,0]-A['phi_'+g][0,0,0])/(2*PI)) for g in 'yz'}
        aa=list(csv.DictReader(open(out/f'phase_terms_n{old}.csv')))
        bb=list(csv.DictReader(open(out/f'phase_terms_n{new}.csv')))
        if not aa or not bb:continue
        error=max(abs(float(b['phase_radians'])-float(a['phase_radians'])-offsets[a['symmetry']]) for a,b in zip(aa,bb))
        rows.append(dict(coarse_n=old,fine_n=new,max_phase_value_change_radians=error))
    write_csv(out/'phase_value_convergence.csv',rows)
    return rows

def main(meshes=(4,8,16,24),params=DEFAULT,nocc=4,output='results'):
    out=Path(output);out.mkdir(parents=True,exist_ok=True)
    if not 0<nocc<8:raise ValueError('nocc must be between 1 and 7')
    audit=symmetry_audit(params);(out/'symmetry_audit.json').write_text(json.dumps(audit,indent=2))
    searches=[gap_search(params,nocc,s) for s in (12,37)]
    (out/'gap_search.json').write_text(json.dumps(searches,indent=2))
    if min(s['gap'] for s in searches)<1e-7:raise ValueError('Gap closing found; no gapped invariant. See gap_search.json')
    # Explicitly audit the previously used reference rank-2 case.
    witness=gap_search(DEFAULT,2);(out/'reference_rank2_gap_witness.json').write_text(json.dumps(witness,indent=2))
    rows=[]
    for n in meshes:
        t=time.time();row=run_mesh(n,params,nocc,out);rows.append(row);write_csv(out/'convergence.csv',rows)
        print(json.dumps(row), 'seconds',round(time.time()-t,2),flush=True)
    plots(out,rows)
    phase_changes=phase_value_convergence(out,list(meshes))
    last=rows[-1];stable=len(rows)>1 and all(r['lift_valid'] for r in rows[-2:]) and (rows[-2]['nu1'],rows[-2]['nu2'])==(last['nu1'],last['nu2'])
    decreasing={a:bool(all(rows[i+1]['frame_'+a]<rows[i]['frame_'+a] for i in range(len(rows)-1))) for a in 'xyz'}
    summary={'params':list(params),'nocc':nocc,'meshes':list(meshes),'stable_last_two_classes':stable,
             'decreasing_frame_steps':decreasing,'final_class':[last['nu1'],last['nu2']],
             'final_stress_lift_valid':last['stress_lift_valid'],'phase_value_convergence':phase_changes,
             'limitations':'Finite-mesh convergence and numerical gap searches are evidence, not an analytic proof. Refine further if any diagnostics fail.'}
    (out/'summary.json').write_text(json.dumps(summary,indent=2));return rows

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--meshes',nargs='+',type=int,default=[4,8,16,24])
    p.add_argument('--params',nargs=8,type=float,default=DEFAULT)
    p.add_argument('--nocc',type=int,default=4);p.add_argument('--output',default='results')
    a=p.parse_args();main(a.meshes,a.params,a.nocc,a.output)
