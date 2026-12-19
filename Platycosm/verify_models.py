#!/usr/bin/env python3
"""Reproduce algebraic/Berry checks for Klein and didicosm, plus QWZ sweep.
Dependencies: numpy, matplotlib. Run: python verify_models.py --out results
All exceptions are recorded; failed lifts are never replaced by rounded values.
"""
import os
for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[name]='1'
import argparse, json, csv, time, platform, gc
from pathlib import Path
LAST_GAP = None
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from dataclasses import dataclass
from itertools import product
pi = np.pi
I2 = np.eye(2, dtype=complex)
sx = np.array([[0,1],[1,0]], complex)
sy = np.array([[0,-1j],[1j,0]], complex)
sz = np.diag([1.,-1.]).astype(complex)
def eig_grid(ham, axes, nocc):
    shape = tuple(map(len, axes))
    nb = ham(np.array([a[0] for a in axes])).shape[0]
    if not 0 < nocc < nb: raise ValueError('Invalid nocc')
    count = int(np.prod(shape))
    E = np.empty((count,nb)); V = np.empty((count,nb,nocc),complex)
    for start in range(0,count,4096):
        stop=min(start+4096,count)
        ix=np.unravel_index(np.arange(start,stop),shape)
        ks=np.column_stack([a[i] for a,i in zip(axes,ix)])
        H=np.asarray([ham(k) for k in ks])
        if not np.allclose(H,H.swapaxes(-1,-2).conj(),atol=1e-11):
            raise ValueError('Non-Hermitian Hamiltonian')
        e,v=np.linalg.eigh(H);E[start:stop]=e;V[start:stop]=v[...,:nocc]
    return E.reshape(*shape,nb),V.reshape(*shape,nb,nocc)

def gap_report(E, nocc):
    """E: array of energies, across brillouin zone, with n bands."""
    global LAST_GAP
    LAST_GAP = {'direct_sampled': float(np.min(E[...,nocc]-E[...,nocc-1])), # Find the minimum local difference
            'indirect_sampled': float(np.min(E[...,nocc])-np.max(E[...,nocc-1]))} # Find the minimum global difference
    return LAST_GAP
def align_frame(previous, raw, tol=1e-8):
    """Polar/Procrustes transport: previous† raw = L S R†, raw -> raw R L†."""
    L,s,Rh = np.linalg.svd(previous.conj().T @ raw) # L S R† = V_{j-1}† U_j

    # Ensure overlap is significant
    if s.min() < tol: # otherwise, the frames are nearly orthogonal and the transport is ill-defined
        raise ValueError('Singular neighboring overlap; refine mesh or check gap')
    return raw @ Rh.conj().T @ L.conj().T, float(s.min()) # V_j = U_j R L†, return the minimum singular value

def smooth_frame(raw):
    """Coordinate-path transport on an OPEN rectangular box. No endpoint repair."""
    V=raw.copy(); shape=V.shape[:-2]; min_s=1.
    for axis in range(len(shape)):
        for lower in np.ndindex(shape[:axis]):
            for j in range(1,shape[axis]):
                q=lower+(j,)+(0,)*(len(shape)-axis-1)
                p=lower+(j-1,)+(0,)*(len(shape)-axis-1)
                V[q],s=align_frame(V[p],V[q]); min_s=min(min_s,s)
    return V,min_s

def frame_report(V):
    """Check ALL interior edges, including edges outside the transport tree."""
    jumps=[]; overlaps=[]
    for axis in range(V.ndim-2):
        a=np.take(V,range(V.shape[axis]-1),axis=axis)
        b=np.take(V,range(1,V.shape[axis]),axis=axis)
        jumps.append(float(np.max(np.linalg.norm(b-a,axis=(-2,-1)))))
        overlaps.append(float(np.min(np.linalg.svd(a.swapaxes(-1,-2).conj()@b,compute_uv=False)))) # compute singular values only
    return {'max_frame_step_by_axis':jumps,'min_overlap_by_axis':overlaps,
            'orthonormality_error':float(np.max(np.abs(V.swapaxes(-1,-2).conj()@V-np.eye(V.shape[-1]))))}
@dataclass # Automatically adds __init__, __repr__, and __eq__ methods
class Affine:
    R: np.ndarray
    t: np.ndarray
    def __call__(self,k): # Call the class as a function to apply the affine transformation to a vector k
        return np.asarray(self.R)@np.asarray(k)+np.asarray(self.t)
    def inverse(self):
        r=np.linalg.inv(self.R); return Affine(r,-r@self.t)
    def compose(self,other):
        return Affine(self.R@other.R,self.R@other.t+self.t)

def exact_index(axes,k,tol=1e-8):
    """Reject off-mesh and out-of-box points; never wrap a nonperiodic frame."""
    out=[]
    for a,x in zip(axes,k):
        j=int(np.rint((x-a[0])/(a[1]-a[0])))
        if j<0 or j>=len(a) or abs(a[j]-x)>tol: raise ValueError(f'Point {k} not on mesh')
        out.append(j)
    return tuple(out)

def symmetry_error(ham,g,U,dim,ns=25):
    rng=np.random.default_rng(17)
    return max(np.linalg.norm(ham(g(k))-U@ham(k)@U.conj().T) 
               for k in rng.uniform(-pi,pi,(ns,dim)))  # Checks the symmetry condition H(g(k)) = U H(k) U†
# def lift_phase(z,tol=1e-7):
#     """Lift a U(1) field on a rectangular box; reject inconsistent non-tree edges."""
#     p=np.angle(z)/(2*pi)
#     for axis in range(p.ndim): p=np.unwrap(p,axis=axis,period=1.)
#     mismatch=0.; max_step=0.
#     for axis in range(p.ndim):
#         dz=np.diff(p,axis=axis)
#         principal=np.angle(np.take(z,range(1,z.shape[axis]),axis=axis)*
#                            np.take(z,range(z.shape[axis]-1),axis=axis).conj())/(2*pi)
#         mismatch=max(mismatch,float(np.max(abs(dz-principal))))
#         max_step=max(max_step,float(np.max(abs(principal))))
#     if mismatch>tol: raise ValueError(f'Phase lift inconsistent on non-tree edges: {mismatch}; refine mesh')
#     return p,max_step

def lift_phase(z, tol=1e-7):
    """Lift a U(1) field on a rectangular grid and check every neighboring edge."""
    z = np.asarray(z, dtype=complex)

    if z.ndim == 0 or any(size == 0 for size in z.shape):
        raise ValueError("z must be a nonempty multidimensional array")
    if not np.all(np.isfinite(z)) or np.any(np.abs(z) == 0):
        raise ValueError("z must contain finite, nonzero complex values")

    # Normalize away small numerical deviations from unit magnitude.
    z = z / np.abs(z)
    p = np.empty(z.shape, dtype=float)

    # Fix the branch at the origin, then propagate through a spanning tree.
    root = (0,) * z.ndim
    p[root] = np.angle(z[root]) / (2 * pi)

    for idx in np.ndindex(z.shape):
        if idx == root:
            continue

        # Use the first available lower-index neighbor as the tree parent.
        for axis, i in enumerate(idx):
            if i > 0:
                parent = list(idx)
                parent[axis] -= 1
                parent = tuple(parent)
                break

        delta = np.angle(z[idx] * z[parent].conjugate()) / (2 * pi)
        p[idx] = p[parent] + delta

    # Check all forward edges, including edges outside the spanning tree.
    max_step = 0.0
    worst = None

    for axis in range(z.ndim):
        if z.shape[axis] < 2:
            continue

        dz = np.diff(p, axis=axis)
        z0 = np.take(z, range(z.shape[axis] - 1), axis=axis)
        z1 = np.take(z, range(1, z.shape[axis]), axis=axis)
        principal = np.angle(z1 * z0.conjugate()) / (2 * pi)

        max_step = max(max_step, float(np.max(np.abs(principal))))
        residual = dz - principal
        loc = np.unravel_index(np.argmax(np.abs(residual)), residual.shape)
        value = float(residual[loc])

        if worst is None or abs(value) > abs(worst["branch_mismatch_cycles"]):
            worst = {
                "axis": axis,
                "edge_index": loc,
                "lift_difference_cycles": float(dz[loc]),
                "principal_difference_cycles": float(principal[loc]),
                "branch_mismatch_cycles": value,
            }

    if worst is not None and abs(worst["branch_mismatch_cycles"]) > tol:
        raise ValueError(
            "Phase lift is inconsistent across the grid: "
            f"axis={worst['axis']}, edge index={worst['edge_index']}, "
            f"lift difference={worst['lift_difference_cycles']:.12g} cycles, "
            f"principal difference="
            f"{worst['principal_difference_cycles']:.12g} cycles, "
            f"branch mismatch={worst['branch_mismatch_cycles']:.12g} cycles. "
            "Check the gap and phase field, then refine the mesh."
        )

    return p, max_step

def sewing_field(axes,V,phase_axes,g,U):
    """B_g(k)=V(k)† U_g V(g^-1 k), phi_g=arg det B_g/(2pi)."""
    z=np.empty(tuple(map(len,phase_axes)),complex); err=0.
    gi=g.inverse()
    for idx in np.ndindex(z.shape):
        k=np.array([a[i] for a,i in zip(phase_axes,idx)])
        B=V[exact_index(axes,k)].conj().T@U@V[exact_index(axes,gi(k))]
        err=max(err,float(np.linalg.norm(B.conj().T@B-np.eye(B.shape[0]))))
        z[idx]=np.linalg.det(B)
    if err>1e-7: raise ValueError(f'Nonunitary sewing matrix: {err}; check symmetry/mesh/subspace')
    p,step=lift_phase(z)
    return p,{'sewing_unitarity':err,'max_phase_step_cycles':step}

def phase_at(axes,p,k):
    return float(p[exact_index(axes,k)])

def integer_result(x,modulus=None,tol=1e-6):
    n=int(np.rint(x)); residual=abs(x-n)
    if residual>tol: raise ValueError(f'Noninteger result {x}; do not round away failure')
    return {'raw':float(x),'integer':n,'class':n if modulus is None else n%modulus,'residual':residual}
def link(A,B):
    M=A.conj().T@B; L,s,Rh=np.linalg.svd(M)
    if s.min()<1e-9: raise ValueError('Singular link')
    return np.linalg.det(L@Rh)

def surface_flux(ham,nocc,origin,a,b,N=30):
    """Oriented plaquette flux for A=i Tr(V†dV); no periodic gauge assumption."""
    origin,a,b=map(np.asarray,(origin,a,b))
    V=np.array([[np.linalg.eigh(ham(origin+i*a/N+j*b/N))[1][:,:nocc]
                 for j in range(N+1)] for i in range(N+1)])
    flux=np.empty((N,N)); min_s=1.
    for i,j in np.ndindex((N,N)):
        corners=[V[i,j],V[i+1,j],V[i+1,j+1],V[i,j+1],V[i,j]]
        z=1.+0j
        for u,v in zip(corners[:-1],corners[1:]):
            min_s=min(min_s,float(np.linalg.svd(u.conj().T@v,compute_uv=False).min()))
            z*=link(u,v)
        flux[i,j]=-np.angle(z)
    return float(flux.sum()), {'max_plaquette_flux':float(abs(flux).max()),'min_link_singular':min_s},flux

def loop_phase(ham,nocc,nodes,N=100,closure=None):
    """Explicit closing map: closure sends initial fiber to final fiber."""
    nodes=np.asarray(nodes,float)
    ks=np.concatenate([np.linspace(a,b,N,endpoint=False) for a,b in zip(nodes[:-1],nodes[1:])]+[nodes[-1:]])
    V=[np.linalg.eigh(ham(k))[1][:,:nocc] for k in ks]
    if closure is None:
        if not np.allclose(nodes[0],nodes[-1]):
            raise ValueError('Specify closure for distinct endpoints')
        closure=np.eye(V[0].shape[0])
    target=closure@V[0]
    if np.linalg.norm(target@target.conj().T-V[-1]@V[-1].conj().T)>1e-7:
        raise ValueError('Closing map does not identify occupied fibers')
    z=1.+0j
    for a,b in zip(V[:-1],V[1:]):z*=link(a,b)
    z*=link(V[-1],target)
    return -np.angle(z)
def qiwuzhang(k,m=1.5):
    x,y=k; return np.sin(x)*sx+np.sin(y)*sy+(m+np.cos(x)+np.cos(y))*sz

def haldane(k,M=0.,t1=1.,t2=.15,phi=pi/2):
    """Honeycomb Haldane in periodic orbital gauge; k=(k.a1,k.a2)."""
    x,y=k
    f=t1*(1+np.exp(1j*x)+np.exp(1j*y))
    # Directed second-neighbor vectors a1, a2-a1, -a2.
    h0=2*t2*np.cos(phi)*(np.cos(x)+np.cos(y-x)+np.cos(y))
    hz=M-2*t2*np.sin(phi)*(np.sin(x)+np.sin(y-x)-np.sin(y))
    return np.array([[h0+hz,f],[f.conjugate(),h0-hz]])

def klein(k,params=(1,3.5,3.5,1,2,1.5,1,1)):
    x,y=k; a,b,c,d,e,f,m,lam=params
    q=a+b*np.exp(1j*x); r=c+d*np.exp(1j*x)
    p=e+f*np.exp(1j*y); s=e-f*np.exp(1j*y)
    H=np.array([[m,q.conjugate(),p.conjugate(),0],[q,m,0,s.conjugate()],
                [p,0,-m,r.conjugate()],[0,s,r,-m]],complex)
    return H+lam*(np.cos(y)*np.kron(sx,sy)+np.sin(y)*np.kron(sy,sy))

def m9(k,params=(1,1,1,1,1,1,.5,1)):
    x,y,z=k; tx,Tx,ty,Ty,tz,Tz,txy,M=params
    xp=Tx*np.exp(1j*x); yp=Ty*np.exp(1j*y)
    h1=np.array([[M,tx+xp.conjugate(),txy,ty+yp],
                 [tx+xp,-M,ty-yp,txy],[txy,ty-yp.conjugate(),M,tx+xp],
                 [ty+yp.conjugate(),txy,tx+xp.conjugate(),-M]])
    h2=np.array([[-M,tx-xp.conjugate(),txy,ty+yp],
                 [tx-xp,M,ty-yp,txy],[txy,ty-yp.conjugate(),-M,tx-xp],
                 [ty+yp.conjugate(),txy,tx-xp.conjugate(),M]])
    T=np.diag([tz-Tz*np.exp(-1j*z)]*2+[tz+Tz*np.exp(-1j*z)]*2)
    return np.block([[h1,T],[T.conj().T,h2]])
G=Affine(np.diag([-1,1]),np.array([0,pi]))
LX=Affine(np.eye(2),np.array([2*pi,0]))
UG=np.kron(I2,sx)
SY=Affine(np.diag([-1,1,-1]),np.array([pi,pi,0]))
SZ=Affine(np.diag([-1,-1,1]),np.array([0,pi,pi]))
UY=np.eye(8)[[5,4,7,6,1,0,3,2]]
UZ=np.eye(8)[[2,3,0,1,6,7,4,5]]

def pi_axes(bounds,n):
    """Integer bounds in units of pi; n intervals per pi, exact symmetry-compatible mesh."""
    return [np.linspace(a*pi,b*pi,(b-a)*n+1) for a,b in bounds]
def didicosm_algebra(nocc=2,n=8,ham=m9,k0=(0,0,0)):
    # Include base-point shifts by 0 or pi/2, with even n.
    axes=pi_axes([(-2,2),(-2,2),(-2,2)],n)
    pa=pi_axes([(-1,2),(-1,2),(-1,2)],n)
    E,raw=eig_grid(ham,axes,nocc); gap=gap_report(E,nocc)
    if gap['direct_sampled']<1e-7:raise ValueError('Gap closed on sampled box')
    V,_=smooth_frame(raw)
    py,dy=sewing_field(axes,V,pa,SY,UY); pz,dz=sewing_field(axes,V,pa,SZ,UZ)
    k=np.asarray(k0,float); p=lambda a,x:phase_at(pa,a,x)
    def rel(a,b,ga,gb):
        return p(a,k)+p(b,ga.inverse()(k))+p(b,gb.inverse()(ga.inverse()(k)))-p(a,gb(gb(k)))+p(b,gb(gb(k)))+p(b,gb(k))
    return (integer_result(rel(py,pz,SY,SZ),4),integer_result(rel(pz,py,SZ,SY),4)),gap,frame_report(V),dy,dz
def klein_algebra(nocc=1,n=20,ham=klein):
    axes=pi_axes([(-3,1),(-2,0)],n); pa=pi_axes([(-1,1),(-1,0)],n)
    E,raw=eig_grid(ham,axes,nocc); gap=gap_report(E,nocc)
    if gap['direct_sampled']<1e-7:raise ValueError('Gap closed on sampled box')
    V,_=smooth_frame(raw)
    pg,dg=sewing_field(axes,V,pa,G,UG)
    pl,dl=sewing_field(axes,V,pa,LX,np.eye(4))
    k=np.array([-pi,0.]); p=lambda a,x:phase_at(pa,a,x)
    value=p(pg,k)+p(pl,G.inverse()(k))-p(pg,LX(k))+p(pl,LX(k))
    return integer_result(value,2),gap,frame_report(V),dg,dl

def klein_flux(nocc=1,N=32,ham=klein):
    F,diag,_=surface_flux(ham,nocc,[-pi,-pi],[2*pi,0],[0,pi],N)
    b=loop_phase(ham,nocc,[[-pi,0],[pi,0]],4*N,np.eye(4))
    return np.array([F/(2*pi)+b/pi]),(diag,)

def didicosm_flux(nocc=2,N=24,ham=m9):
    F1,d1,_=surface_flux(ham,nocc,[-pi,-pi/2,-pi],[pi,pi,0],[0,0,2*pi],N)
    F2,d2,_=surface_flux(ham,nocc,[-pi/2,-pi,-pi],[0,2*pi,0],[pi,0,pi],N)
    b1=loop_phase(ham,nocc,[[0,pi/2,0],[0,pi/2,pi]],4*N,UZ)
    b2=loop_phase(ham,nocc,[[pi/2,0,0],[pi/2,pi,0]],4*N,UY)
    return np.array([F1/(2*pi)-2*b1/pi,F2/(2*pi)+2*b2/pi]),(d1,d2)

def chern_algebra(ham,n=16):
    axes=pi_axes([(-3,1),(-3,1)],n); pa=pi_axes([(-1,1),(-1,1)],n)
    E,raw=eig_grid(ham,axes,1);gap=gap_report(E,1)
    if gap['direct_sampled']<1e-7: raise ValueError('Gap closed on sampled box')
    V,_=smooth_frame(raw)
    tx=Affine(np.eye(2),np.array([2*pi,0.])); ty=Affine(np.eye(2),np.array([0.,2*pi]))
    px,dx=sewing_field(axes,V,pa,tx,np.eye(2));py,dy=sewing_field(axes,V,pa,ty,np.eye(2))
    k=np.array([pi,pi]);p=lambda a,x:phase_at(pa,a,x)
    c=p(px,k)+p(py,tx.inverse()(k))-p(px,ty.inverse()(k))-p(py,k)
    return integer_result(c),gap,(dx,dy)

def encode(x):
    if isinstance(x,np.ndarray):return x.tolist()
    if isinstance(x,np.generic):return x.item()
    raise TypeError(type(x).__name__)

def checkpoint(out,data):
    tmp=out/'results.tmp'
    tmp.write_text(json.dumps(data,indent=2,default=encode))
    tmp.replace(out/'results.json')

def capture(fn):
    global LAST_GAP
    LAST_GAP=None; t=time.monotonic()
    try:
        result=fn()
        return {'status':'success','result':result,'sampled_gaps':LAST_GAP,'seconds':time.monotonic()-t}
    except Exception as exc:
        # Record numerical failures and unexpected errors explicitly, without hiding their type.
        return {'status':'failed','error_type':type(exc).__name__,'error':str(exc),
                'sampled_gaps':LAST_GAP,'seconds':time.monotonic()-t}
    finally:
        gc.collect()

def algebra_classes(run,model):
    if run['status']!='success':return None
    result=run['result'][0]
    return [x['class'] for x in result] if model=='didicosm' else [result['class']]

def best_algebra(row):
    return next((x for x in reversed(row['algebra']) if x['status']=='success'),row['algebra'][-1])

def row_summary(row,model,tol):
    alg=best_algebra(row); ac=algebra_classes(alg,model)
    good=[r for r in row['berry'] if r['status']=='success']
    berry=good[-1] if good else None
    raw=np.asarray(berry['result'][0]) if berry else None
    residual=float(np.max(abs(raw-np.rint(raw)))) if raw is not None else None
    modulus=4 if model=='didicosm' else 2
    bc=(np.rint(raw).astype(int)%modulus).tolist() if raw is not None and residual<=tol else None
    agreement='not comparable' if ac is None or bc is None else ('match' if ac==bc else 'different')
    return ac,raw,bc,residual,agreement

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',default='results')
    parser.add_argument('--klein-n',type=int,nargs='+',default=[20,40])
    parser.add_argument('--didicosm-n',type=int,nargs='+',default=[8,16])
    parser.add_argument('--qwz-n',type=int,nargs='+',default=[16,32])
    parser.add_argument('--flux-N',dest='flux_N',type=int,nargs='+',default=[32,64])
    parser.add_argument('--klein-params',type=float,nargs=8,default=[1,3.5,3.5,1,2,1.5,1,1])
    parser.add_argument('--didicosm-params',type=float,nargs=8,default=[1,1,1,1,1,1,.5,1])
    parser.add_argument('--berry-integer-tol',type=float,default=1e-3)
    args=parser.parse_args()
    if any(n<2 for n in args.klein_n+args.didicosm_n+args.qwz_n+args.flux_N):parser.error('Resolutions must be >=2')
    if any(n%2 for n in args.didicosm_n):parser.error('Didicosm algebra requires even n')
    out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    data={'config':vars(args),'versions':{'python':platform.python_version(),'numpy':np.__version__,'matplotlib':matplotlib.__version__},'klein':[],'didicosm':[],'qwz':[],'symmetry_checks':{}}
    for model,base,params,af,bf,ns,fillings in [
        ('klein',klein,args.klein_params,klein_algebra,klein_flux,args.klein_n,range(1,4)),
        ('didicosm',m9,args.didicosm_params,didicosm_algebra,didicosm_flux,args.didicosm_n,range(1,8))]:
        ham=lambda k,base=base,params=params:base(k,tuple(params))
        symmetries=[('G',G,UG)] if model=='klein' else [('Y',SY,UY),('Z',SZ,UZ)]
        for label,g,u in symmetries:
            err=float(symmetry_error(ham,g,u,2 if model=='klein' else 3));data['symmetry_checks'][model+'_'+label]=err
            if err>1e-7:raise ValueError(f'{model} symmetry {label} fails: {err}')
        for nocc in fillings:
            row={'nocc':nocc,'algebra':[],'berry':[]};data[model].append(row)
            for n in ns:
                print(f'{model} nocc={nocc} algebra n={n}',flush=True)
                a=capture(lambda:af(nocc=nocc,n=n,ham=ham));a['resolution']=n;row['algebra'].append(a);checkpoint(out,data)
                print(a['status'],a.get('error',''),flush=True)
                if a['status']=='success':break
            for N in args.flux_N:
                print(f'{model} nocc={nocc} Berry N={N}',flush=True)
                b=capture(lambda:bf(nocc=nocc,N=N,ham=ham));b['resolution']=N;row['berry'].append(b);checkpoint(out,data)
                print(b['status'],b['result'][0] if b['status']=='success' else b['error'],flush=True)
            print('COMPARISON',row_summary(row,model,args.berry_integer_tol),flush=True)
    for mass in np.linspace(-4,4,30):
        row={'m':float(mass),'attempts':[]};data['qwz'].append(row)
        for n in args.qwz_n:
            a=capture(lambda:chern_algebra(lambda k:qiwuzhang(k,m=mass),n=n));a['resolution']=n;row['attempts'].append(a);checkpoint(out,data)
            if a['status']=='success':break
        print('QWZ',mass,a['status'],a['result'][0] if a['status']=='success' else a['error'],flush=True)

if __name__=='__main__':main()
