"""Sharpness and purpose-designed finite-shot examples; seed 202612111/112."""
from spectral_common import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
RNG=np.random.default_rng(202612111)
def sample(model,N,rep):
    return sample_model(model,N,rep,RNG)

rows=[]
for ell in range(1,5):
    k,psi,V,PV,PW,alpha,H,e,f,v0=construction(ell)
    base=eigvalsh(H-U*PW)[0]
    for h in np.geomspace(1e-6,.3,45):
        v,c=vector(ell,h,k,psi); D=np.outer(v,v.conj()); D_w=PW@D@PW
        eps=c*c*h**(2*ell+2)
        vis=norm(PV@D@PV,2); dist=norm(D-D_w,2); cross=norm(PV@D@PW,2)
        loss=base-eigvalsh(H-D)[0]; delta,eta=bound(ell,k,V,alpha,eps)
        vn,_=vector(ell,-h,k,psi); Dn=np.outer(vn,vn.conj()); negative_ground=eigvalsh(H-Dn)[0]
        # Verify exact trigonometric identity at off-grid points.
        t=np.linspace(-2.2,2.7,39); qs=np.abs(v.conj()@(psi[:,None]*np.exp(-1j*k[:,None]*t)))**2
        identity=np.max(np.abs(qs-c*c*(np.sin(t)**(2*ell+2)+h**(2*ell+2))))
        alias_error=np.max(np.abs(qs-np.abs(vn.conj()@(psi[:,None]*np.exp(-1j*k[:,None]*t)))**2))
        assert alias_error<2e-14 and identity<2e-14 and vis<=delta+1e-12 and dist<=eta+1e-12 and loss<=eta+1e-12
        rows.append(dict(ell=ell,dimension=len(k),h=h,eps=eps,alpha=alpha,visible=vis,distance=dist,cross=cross,spectral_excess=loss,visible_bound=delta,distance_bound=eta,exact_envelope=base,ground=eigvalsh(H-D)[0],identity_error=identity,alias_curve_error=alias_error,negative_ground=negative_ground,alias_ground_gap=negative_ground-eigvalsh(H-D)[0]))
write('stability_scaling.csv',rows)
slopes=[]
for ell in range(1,5):
    rr=[r for r in rows if r['ell']==ell and r['h']<=1e-4]
    ss={key:np.polyfit(np.log([r['eps'] for r in rr]),np.log([r[key] for r in rr]),1)[0] for key in ['visible','distance','spectral_excess','alias_ground_gap']}
    slopes.append(dict(ell=ell,dimension=2*ell+3,theory_visible=1/(ell+1),theory_distance=1/(2*ell+2),**ss))
write('stability_slopes.csv',slopes)
fig,ax=plt.subplots(figsize=(6.4,3.9))
for ell in range(1,5):
    rr=[r for r in rows if r['ell']==ell and r['spectral_excess']>0]; ax.loglog([r['eps'] for r in rr],[r['spectral_excess'] for r in rr],'.-',label=rf'$\ell={ell}$')
ax.set_xlabel('Exact jet tolerance $\\varepsilon$'); ax.set_ylabel('Excess ground-energy lowering'); ax.grid(True,which='both',alpha=.18); ax.legend(ncol=2); fig.tight_layout(); fig.savefig(FIG/'stability_scaling.pdf'); plt.close(fig)


rep=100; out=[]; sums=[]
for ell in [1,2]:
    k,psi,V,PV,PW,alpha,H,e,f,v0=construction(ell,True); D0=np.outer(v0,v0.conj()); E0=eigvalsh(H-U*PW)[0]
    M=4*(ell+1)+1; t=2*np.pi*np.arange(M)/M; states=psi[:,None]*np.exp(-1j*k[:,None]*t)
    freqs=np.arange(-2*(ell+1),2*(ell+1)+1)
    # q(t)=sum c_w exp(-i w t); coefficient j = sum c_w (-iw)^j/j!
    W=np.real(np.array([((-1j*freqs)**j/factorial(j))@np.exp(1j*freqs[:,None]*t)/M for j in range(2*ell+1)]))
    perp=null_space(psi.conj()[None,:]); vals,Ucrit=eigh(perp.conj().T@(H-U*PW)@perp); x=perp@Ucrit[:,0]
    # Probe selection uses only nominal H, u and the amplitude subspace, not the alternative Dh.
    ecrit=PW@x/norm(PW@x); fcrit=PV@x/norm(PV@x)
    assert abs(vals[0])<1e-12 and abs(abs(np.vdot(ecrit,e))-1)<1e-10 and abs(abs(np.vdot(fcrit,f))-1)<1e-10
    extra=((ecrit+fcrit)/np.sqrt(2))[:,None]
    contrast=np.column_stack(((ecrit+fcrit)/np.sqrt(2),(ecrit-fcrit)/np.sqrt(2)))
    xstate=x[:,None]; psistate=psi[:,None]
    for h in [.15,.30]:
        v,c=vector(ell,h,k,psi); Dh=np.outer(v,v.conj()); H0=H-D0; Hh=H-Dh
        truth=np.real(np.sum(states.conj()*((H0-Hh)@states),axis=0)); truth_extra=float(np.real((extra.conj().T@(H0-Hh)@extra)[0,0])); eps_exact=c*c*h**(2*ell+2)
        truth_contrast=float(np.real(np.sum(contrast[:,0].conj()*((H0-Hh)@contrast[:,0]))-np.sum(contrast[:,1].conj()*((H0-Hh)@contrast[:,1]))))
        truth_critical=float(np.real(np.vdot(x,(H0-Hh)@x))); true_rayleigh=float(np.real(np.vdot(psi,Hh@psi)-np.vdot(x,Hh@x)))
        for budget in [10000,1000000,10000000]: # total preparations for two energies
            N=budget//(2*M); Ne=budget//2
            for name,noise in [('ideal',(0.,0.,0.)),('mild',(.002,.001,.001))]:
                a,b=energy_model(H0,states,noise),energy_model(Hh,states,noise)
                ae,be=energy_model(H0,extra,noise),energy_model(Hh,extra,noise)
                ac,bc=energy_model(H0,contrast,noise),energy_model(Hh,contrast,noise)
                # matched-budget comparison: independent extra probe vs whole curve settings
                dif=sample(a,N,rep)-sample(b,N,rep); ed=sample(ae,Ne,rep)-sample(be,Ne,rep)
                # familywise 95% per method; not simultaneous across three method comparisons
                radii=rad(a,b,N,np.eye(M),.05); jr=rad(a,b,N,W,.05); er=rad(ae,be,Ne,np.ones((1,1)),.05)[0]
                detect=np.any(np.abs(dif)>radii,axis=1); jet=np.any(np.abs(dif@W.T)>jr,axis=1); ext=np.abs(ed[:,0])>er
                Nc=budget//4; cw=np.array([[1.,-1.]])
                cd=sample(ac,Nc,rep)-sample(bc,Nc,rep); cr=rad(ac,bc,Nc,cw,.05)[0]
                con=np.abs((cd@cw.T)[:,0])>cr
                ax,bx=energy_model(H0,xstate,noise),energy_model(Hh,xstate,noise)
                px=energy_model(Hh,psistate,noise)
                xr=rad(ax,bx,Ne,np.ones((1,1)),.05)[0]; rr=rad(px,bx,Ne,np.ones((1,1)),.05)[0]
                critical=np.abs((sample(ax,Ne,rep)-sample(bx,Ne,rep))[:,0])>xr
                rayleigh=(sample(px,Ne,rep)-sample(bx,Ne,rep))[:,0]>rr
                # independent nominal-vs-perturbed jet estimation, absolute confidence tube about zero
                an=energy_model(H,states,noise); qd=sample(an,N,rep)-sample(b,N,rep); qw=qd@W.T; qr=rad(an,b,N,W,.05); eps_up=np.max(np.abs(qw)+qr,axis=1)
                eps_cov=np.all(np.abs(qw-np.r_[eps_exact,np.zeros(2*ell)])<=qr+1e-12,axis=1)
                eta=np.array([bound(ell,k,V,alpha,x)[1] for x in eps_up]); gap=E0-eigvalsh(Hh)[0]
                for i in range(rep):out.append(dict(ell=ell,h=h,budget=budget,noise=name,trial=i,curve_detect=int(detect[i]),jet_detect=int(jet[i]),extra_detect=int(ext[i]),contrast_detect=int(con[i]),critical_detect=int(critical[i]),rayleigh_cert=int(rayleigh[i]),rayleigh_violation=int(rayleigh[i] and true_rayleigh<=0),jet_coverage=int(eps_cov[i]),eps_upper=eps_up[i],distance_bound=eta[i],spectral_bound_ok=int(gap<=eta[i]+1e-12)))
                sums.append(dict(ell=ell,h=h,budget=budget,noise=name,settings=M,curve_shots=2*M*N,extra_shots=2*Ne,contrast_shots=4*Nc,curve_signal=max(abs(truth)),extra_signal=truth_extra,contrast_signal=truth_contrast,critical_signal=truth_critical,rayleigh_gain=true_rayleigh,curve_radius=max(radii),extra_radius=er,contrast_radius=cr,critical_radius=xr,rayleigh_radius=rr,curve_accept=int(detect.sum()),jet_accept=int(jet.sum()),extra_accept=int(ext.sum()),contrast_accept=int(con.sum()),critical_accept=int(critical.sum()),rayleigh_accept=int(rayleigh.sum()),rayleigh_violations=int(rayleigh.sum()) if true_rayleigh<=0 else 0,coverage=int(eps_cov.sum()),median_eps=float(np.median(eps_up)),median_eta=float(np.median(eta)),informative=int(np.sum(eta<1-1e-12)),spectral_violations=int(np.sum(gap>eta+1e-12)),exact_eps=eps_exact,ground_excess=gap))
write('stability_shots.csv',out);write('stability_shot_summary.csv',sums)
print('slopes',slopes)
for r in sums:
    if r['budget']==1000000: print(r)
print('records',len(out),'coverage',sum(r['jet_coverage'] for r in out),'violations',sum(not r['spectral_bound_ok'] for r in out),'rayleigh violations',sum(r['rayleigh_violation'] for r in out))
# Exact sign ambiguity and null controls at fixed matched budget. New independent seed.
RNG=np.random.default_rng(202612112); ar=[]; ars=[]
for ell in [1,2]:
    k,psi,V,PV,PW,alpha,H,e,f,v0=construction(ell,True)
    perp=null_space(psi.conj()[None,:]); _,Ucrit=eigh(perp.conj().T@(H-U*PW)@perp); x=perp@Ucrit[:,0]
    ecrit=PW@x/norm(PW@x); fcrit=PV@x/norm(PV@x); contrast=np.column_stack(((ecrit+fcrit)/np.sqrt(2),(ecrit-fcrit)/np.sqrt(2)))
    M=4*(ell+1)+1; t=2*np.pi*np.arange(M)/M; states=psi[:,None]*np.exp(-1j*k[:,None]*t); freqs=np.arange(-2*(ell+1),2*(ell+1)+1)
    W=np.real(np.array([((-1j*freqs)**j/factorial(j))@np.exp(1j*freqs[:,None]*t)/M for j in range(2*ell+1)])); budget=1000000; N=budget//(2*M); Nc=budget//4; Ne=budget//2; cw=np.array([[1.,-1.]])
    for kind,h in [('null',0.),('alias',.15),('alias',.30)]:
        va,_=vector(ell,-h,k,psi); vb,_=vector(ell,h,k,psi); Ha=H-np.outer(va,va.conj()); Hb=H-np.outer(vb,vb.conj())
        sig=np.real(np.sum(states.conj()*((Ha-Hb)@states),axis=0)); assert max(abs(sig))<1e-12
        gap=float(eigvalsh(Ha)[0]-eigvalsh(Hb)[0]); con_true=float(np.real(np.vdot(contrast[:,0],(Ha-Hb)@contrast[:,0])-np.vdot(contrast[:,1],(Ha-Hb)@contrast[:,1])))
        for name,noise in [('ideal',(0.,0.,0.)),('mild',(.002,.001,.001))]:
            a,b=energy_model(Ha,states,noise),energy_model(Hb,states,noise)
            ac,bc=energy_model(Ha,contrast,noise),energy_model(Hb,contrast,noise)
            ax,bx=energy_model(Ha,x[:,None],noise),energy_model(Hb,x[:,None],noise)
            dif=sample(a,N,rep)-sample(b,N,rep); cd=sample(ac,Nc,rep)-sample(bc,Nc,rep); xd=sample(ax,Ne,rep)-sample(bx,Ne,rep)
            curve=np.any(np.abs(dif)>rad(a,b,N,np.eye(M),.05),axis=1); jet=np.any(np.abs(dif@W.T)>rad(a,b,N,W,.05),axis=1); con=np.abs((cd@cw.T)[:,0])>rad(ac,bc,Nc,cw,.05)[0]; critical=np.abs(xd[:,0])>rad(ax,bx,Ne,np.ones((1,1)),.05)[0]
            for i in range(rep):ar.append(dict(ell=ell,h=h,case=kind,noise=name,trial=i,curve_detect=int(curve[i]),jet_detect=int(jet[i]),contrast_detect=int(con[i]),critical_detect=int(critical[i])))
            ars.append(dict(ell=ell,h=h,case=kind,noise=name,curve_signal=max(abs(sig)),contrast_signal=con_true,ground_gap=gap,curve_accept=int(curve.sum()),jet_accept=int(jet.sum()),contrast_accept=int(con.sum()),critical_accept=int(critical.sum()),curve_shots=2*M*N,contrast_shots=4*Nc,critical_shots=2*Ne))
write('stability_alias_trials.csv',ar);write('stability_alias_summary.csv',ars)
print('alias and null records',len(ar))
