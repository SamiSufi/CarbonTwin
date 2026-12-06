"""CarbonTwin screening model. SI internally; no compositional/geomechanical solver."""
import numpy as np
from scipy.linalg import solve_banded
from pydantic import BaseModel, Field
from typing import Literal

YEAR=365.25*86400
MD=9.869233e-16
class Case(BaseModel):
    area: float=Field(50,gt=0,le=2000)
    thickness: float=Field(100,gt=0,le=1000)
    porosity: float=Field(22,gt=0,lt=60)
    permeability: float=Field(150,gt=0,le=10000)
    pressure: float=Field(20,gt=0,le=100)
    limit: float=Field(32,gt=0,le=150)
    density: float=Field(650,gt=0,le=1500)
    viscosity: float=Field(0.5,gt=0,le=10)
    compressibility: float=Field(0.001,gt=0,le=0.1)
    efficiency: float=Field(4,gt=0,le=100)
    saturation: float=Field(35,gt=0,le=100)
    rate: float=Field(1,ge=0,le=20)
    injection: int=Field(20,ge=1,le=100)
    monitoring: int=Field(80,ge=0,le=200)
    boundary: Literal['open','closed']='open'
    well_radius: float=Field(.15,gt=0,le=2)
    capex: float=Field(150,ge=0,le=1e5)
    opex: float=Field(12,ge=0,le=1e4)
    revenue: float=Field(40,ge=0,le=1e4)
    discount: float=Field(8,ge=0,le=50)
    uncertainty: float=Field(25,ge=0,le=60)

def run(c:Case, steps_per_year=12, cells=100):
    # Single-phase slightly compressible radial pressure, fixed equivalent injection volume.
    phi=c.porosity/100; h=c.thickness; area=c.area*1e6; R=np.sqrt(area/np.pi+c.well_radius**2)
    if R<=c.well_radius: raise ValueError('Reservoir must exceed well radius')
    k=c.permeability*MD; mu=c.viscosity*1e-3; ct=c.compressibility/1e6
    edges=np.geomspace(c.well_radius,R,cells+1); r=np.sqrt(edges[:-1]*edges[1:]); vol=np.pi*h*np.diff(edges**2)
    storage=phi*ct*vol; dt=YEAR/steps_per_year
    T=2*np.pi*k*h/(mu*np.log(r[1:]/r[:-1])); Tout=2*np.pi*k*h/(mu*np.log(R/r[-1])) if c.boundary=='open' else 0.
    diag=storage/dt; diag[:-1]+=T; diag[1:]+=T; diag[-1]+=Tout
    ab=np.zeros((3,cells)); ab[1]=diag; ab[0,1:]=-T; ab[2,:-1]=-T
    q=c.rate*1e9/c.density/YEAR; p=np.zeros(cells); halfwell=mu*np.log(r[0]/c.well_radius)/(2*np.pi*k*h)
    times=[0.]; bh=[c.pressure]; mass=[0.]; radius=[0.]; profiles=[p.tolist()]; closure=[0.]; cumulative_out=0.; injected_vol=0.
    maxbh=c.pressure
    for i in range(1,(c.injection+c.monitoring)*steps_per_year+1):
        flowing=i<=c.injection*steps_per_year; qi=q if flowing else 0.
        rhs=storage/dt*p; rhs[0]+=qi; p=solve_banded((1,1),ab,rhs,check_finite=False)
        cumulative_out+=Tout*p[-1]*dt; injected_vol+=qi*dt
        current_bh=c.pressure+(p[0]+qi*halfwell)/1e6; maxbh=max(maxbh,current_bh)
        if i%steps_per_year==0:
            m=min(i/steps_per_year,c.injection)*c.rate
            plume=np.sqrt(m*1e9/(np.pi*h*phi*(c.saturation/100)*c.density)) if m else 0.
            times.append(i/steps_per_year); bh.append(current_bh); mass.append(m); radius.append(plume/1000); profiles.append((p/1e6).tolist()); closure.append(abs(injected_vol-cumulative_out-np.dot(storage,p))/max(injected_vol,1.))
    pv=area*h*phi; capacity=pv*c.density*c.efficiency/100/1e9; total=c.rate*c.injection
    cash=[-c.capex]+[(c.revenue-c.opex)*c.rate]*c.injection
    df=(1+c.discount/100)**np.arange(len(cash)); npv=float(np.sum(np.array(cash)/df)); disc_mass=float(np.sum(c.rate/df[1:])); level=(c.capex+float(np.sum(c.opex*c.rate/df[1:])))/disc_mass if disc_mass else None
    # linearity of fixed-mobility pressure equation permits a pressure-limited constant rate estimate
    maxrate=max(0.,c.rate*(c.limit-c.pressure)/(maxbh-c.pressure)) if maxbh>c.pressure else None
    return dict(time=times,bhp=bh,mass=mass,plume=radius,profiles=profiles,radii=(r/1000).tolist(),closure=closure,peak=maxbh,margin=c.limit-maxbh,capacity=capacity,pore_volume=pv/1e6,total=total,domain_radius=R/1000,maxrate=maxrate,npv=npv,levelized=level,discounted_mass=disc_mass,pressure_ok=bool(maxbh<=c.limit),capacity_ok=total<=capacity,plume_ok=bool(radius[-1]<=R/1000),model='Radial single-phase pressure + volumetric sharp-front proxy')

def ensemble(c:Case,n=48):
    rng=np.random.default_rng(42); u=c.uncertainty/100; rows=[]
    for _ in range(n):
        factors=rng.uniform(1-u,1+u,4)
        v=c.model_copy(update={'permeability':c.permeability*factors[0],'porosity':min(59.9,c.porosity*factors[1]),'thickness':c.thickness*factors[2],'compressibility':c.compressibility*factors[3]})
        a=run(v,steps_per_year=4,cells=60); rows.append([*factors,a['peak'],a['capacity'],a['plume'][-1]])
    ar=np.array(rows); quant=np.percentile(ar[:,4:],[10,50,90],axis=0).tolist(); corr=[]
    for j,name in enumerate(['Permeability','Porosity','Thickness','Compressibility']):
        corr.append({'name':name,'value':float(np.corrcoef(ar[:,j],ar[:,4])[0,1]) if u and np.std(ar[:,4])>1e-10 else 0.})
    return dict(samples=n,quantiles=quant,peaks=ar[:,4].tolist(),capacities=ar[:,5].tolist(),correlation=corr,exceedance=float(np.mean(ar[:,4]>c.limit)))
