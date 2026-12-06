"""CarbonTwin Streamlit frontend; shares the original numerical engine."""
import json
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from engine import Case, run, ensemble

st.set_page_config(page_title='CarbonTwin | Geological Storage Intelligence',page_icon='◈',layout='wide')
st.markdown('''<style>
:root{color-scheme:dark}.stApp{background:#0b1422;color:#e5edf6}[data-testid="stSidebar"]{background:#101e2f}[data-testid="stHeader"]{background:#0b1422}[data-testid="stMetric"]{background:#142235;border:1px solid #29394b;padding:16px;border-radius:9px}[data-testid="stMetricLabel"] p{color:#a8b9ca}[data-testid="stMetricValue"]{color:#e8f5f5}.block-container{padding-top:2.2rem;max-width:1500px}h1,h2,h3{letter-spacing:-.035em}div[data-testid="stCaptionContainer"]{color:#99afc3}div[data-testid="stMarkdownContainer"] p{line-height:1.55} .brand{font-size:28px;letter-spacing:.07em;font-weight:750;color:#e2edf5}.brand span{color:#2dd4bf}.eyebrow{font-size:11px;letter-spacing:.18em;color:#8fa6ba;text-transform:uppercase}.stButton button[kind="primary"]{background:#147c75;color:white;border-color:#2dd4bf} </style>''',unsafe_allow_html=True)
TEAL='#2dd4bf'; BLUE='#80aaff'; AMBER='#eeb65c'; FG='#c6d5e4'

def styled(fig, height=340, **kw):
    fig.update_layout(template='plotly_dark',paper_bgcolor='#142235',plot_bgcolor='#142235',font=dict(color=FG,size=12),margin=dict(l=55,r=28,t=30,b=50),height=height,**kw)
    return fig

def curve(x,y,name,color=TEAL):
    return go.Scatter(x=x,y=y,mode='lines',name=name,line=dict(color=color,width=2.5))

def surface(r,z,color,opacity):
    a=np.linspace(0,2*np.pi,65); rr=np.array([0,r])[:,None]; x=rr*np.cos(a); y=rr*np.sin(a)
    return go.Surface(x=x,y=y,z=np.full_like(x,z),colorscale=[[0,color],[1,color]],opacity=opacity,showscale=False,hoverinfo='skip')

def cylinder(r,h,color,opacity):
    a=np.linspace(0,2*np.pi,65); x=np.tile(r*np.cos(a),(2,1)); y=np.tile(r*np.sin(a),(2,1)); z=np.tile(np.array([-h,0])[:,None],(1,len(a)))
    return go.Surface(x=x,y=y,z=z,colorscale=[[0,color],[1,color]],opacity=opacity,showscale=False,hoverinfo='skip')

def scene(c,d,i,mode):
    R=d['domain_radius']; h=c.thickness/1000; pl=d['plume'][i]; ext=max(R,pl)*1.08
    f=go.Figure([surface(R,-h,'#8c7861',.5),cylinder(R,h,'#536f85',.18),surface(R,.03,'#7a8d9d',.19)])
    if mode=='CO₂ plume proxy' and pl>0:
        f.add_traces([cylinder(pl,h,'#21c9bd',.72),surface(pl,0,'#35d9cf',.8),surface(pl,-h,'#138c8d',.5)])
    if mode=='Pressure buildup':
        rr=np.array([0,*d['radii'],R]); p=np.array([d['profiles'][i][0],*d['profiles'][i],0 if c.boundary=='open' else d['profiles'][i][-1]]); a=np.linspace(0,2*np.pi,65); x=rr[:,None]*np.cos(a); y=rr[:,None]*np.sin(a)
        f.add_trace(go.Surface(x=x,y=y,z=np.full_like(x,-h*.05),surfacecolor=np.tile(p[:,None],(1,len(a))),colorscale='Viridis',cmin=0,cmax=max(.001,max(z[0] for z in d['profiles'])),colorbar=dict(title='ΔP MPa'),hovertemplate='ΔP %{surfacecolor:.3f} MPa<extra></extra>'))
    f.add_trace(go.Scatter3d(x=[0,0],y=[0,0],z=[h*.7,-h*.8],mode='lines+markers',line=dict(color='#f4e4b0',width=7),marker=dict(size=3),name='Injection well'))
    return styled(f,510,showlegend=False,scene=dict(bgcolor='#142235',aspectmode='manual',aspectratio=dict(x=1,y=1,z=.48),xaxis=dict(title='X (km)',range=[-ext,ext]),yaxis=dict(title='Y (km)',range=[-ext,ext]),zaxis=dict(title='Relative Z (km)',range=[-h*1.2,max(h*.9,.04)]),camera=dict(eye=dict(x=1.5,y=1.5,z=.95))),uirevision='reservoir')

@st.cache_data(show_spinner=False,max_entries=32)
def solve(inputs): return run(Case(**inputs))
@st.cache_data(show_spinner=False,max_entries=16)
def uncertain(inputs): return ensemble(Case(**inputs))

if 'inputs' not in st.session_state: st.session_state.inputs=Case().model_dump()
current=Case(**st.session_state.inputs)
with st.sidebar:
    st.markdown('<div class="brand">CARBON<span>TWIN</span></div><div class="eyebrow">Geological storage intelligence</div>',unsafe_allow_html=True)
    st.divider(); page=st.radio('WORKSPACE',['Reservoir overview','Uncertainty analysis','Storage economics','Model assurance'],label_visibility='collapsed')
    st.divider(); st.caption('MODEL CONFIGURATION · SI UNITS')
    with st.form('case'):
        params={}
        def num(key,label,lo,hi,step=None):
            val=getattr(current,key); opts=dict(min_value=lo,max_value=hi,value=val,key='field_'+key)
            if step is not None: opts['step']=step
            params[key]=st.number_input(label,**opts)
        with st.expander('Reservoir properties',expanded=True):
            num('area','Area (km²)',.01,2000.,1.); num('thickness','Net thickness (m)',.1,1000.,5.); num('porosity','Porosity (%)',.1,59.9,1.); num('permeability','Permeability (mD)',.01,10000.,10.); num('pressure','Initial pressure (MPa)',.01,100.,.5); num('limit','Input pressure threshold (MPa)',.01,150.,.5); params['boundary']=st.selectbox('Outer boundary',['open','closed'],index=['open','closed'].index(current.boundary))
        with st.expander('Fluid and rock properties'):
            num('density','CO₂ density (kg/m³)',.1,1500.,10.); num('viscosity','Effective viscosity (mPa·s)',.001,10.,.05); num('compressibility','Total compressibility (MPa⁻¹)',.000001,.1,.0001); num('efficiency','Storage efficiency (%)',.01,100.,.5); num('saturation','Average plume saturation (%)',.01,100.,5.)
        with st.expander('Injection and monitoring'):
            num('rate','Injection rate (Mt/year)',0.,20.,.1); num('injection','Injection duration (years)',1,100,1); num('monitoring','Monitoring duration (years)',0,200,1); num('well_radius','Well radius (m)',.001,2.,.01)
        with st.expander('Economics and uncertainty'):
            num('capex','Initial CAPEX (USD M)',0.,100000.,10.); num('opex','Storage OPEX (USD/t)',0.,10000.,1.); num('revenue','Revenue (USD/t)',0.,10000.,1.); num('discount','Discount rate (%)',0.,50.,.5); num('uncertainty','Uniform input variation (±%)',0.,60.,5.)
        submitted=st.form_submit_button('Run reservoir model',type='primary',use_container_width=True)
    if submitted:
        try:
            c=Case(**params); solve(c.model_dump()); st.session_state.inputs=c.model_dump()
        except Exception as exc: st.error(str(exc))
    st.caption('Research preview · v0.2 · Screening only')
c=Case(**st.session_state.inputs); d=solve(c.model_dump()); end=int(d['time'][-1])
st.markdown('<div class="eyebrow">CarbonTwin / Engineering workspace / Research preview</div>',unsafe_allow_html=True)
st.title(page)
st.caption(f"Axisymmetric saline aquifer screening · {c.boundary.title()} boundary · {c.injection} yr injection + {c.monitoring} yr monitoring · Synthetic user-defined case")
if page=='Reservoir overview':
    cols=st.columns(4); cols[0].metric('Planned injected CO₂',f"{d['total']:.2f} Mt"); cols[1].metric('Volumetric capacity',f"{d['capacity']:.2f} Mt"); cols[2].metric('Peak bottomhole pressure',f"{d['peak']:.2f} MPa"); cols[3].metric('Pressure margin',f"{d['margin']:.2f} MPa")
    if not all([d['pressure_ok'],d['capacity_ok'],d['plume_ok']]): st.warning('Screening threshold exceeded: '+', '.join(label for ok,label in [(d['pressure_ok'],'pressure'),(d['capacity_ok'],'volumetric capacity'),(d['plume_ok'],'plume domain')] if not ok))
    else: st.caption('All three input screening thresholds satisfied; this is not a containment or operating safety assessment.')
    a,b=st.columns([1.6,1]);
    with a:
        st.subheader('3D reservoir workspace'); mode=st.radio('Display',['CO₂ plume proxy','Pressure buildup'],horizontal=True); i=st.slider('Simulation year',0,end,min(c.injection,end),key=f'year_{end}_{c.injection}'); st.plotly_chart(scene(c,d,i,mode),use_container_width=True,config={'displaylogo':False}); st.caption('Schematic geometry; vertical exaggeration. Plume proxy assumes fixed saturation, density and thickness; no post-injection migration.')
    with b:
        st.subheader('Pressure evolution'); f=go.Figure([curve(d['time'],d['bhp'],'Bottomhole pressure'),curve([0,end],[c.limit,c.limit],'Input threshold',AMBER)]); f.update_layout(xaxis_title='Year',yaxis_title='Pressure (MPa)'); st.plotly_chart(styled(f,290),use_container_width=True); st.subheader('Injection and plume extent'); f=go.Figure([curve(d['time'],d['mass'],'Injected mass'),go.Scatter(x=d['time'],y=d['plume'],name='Plume radius proxy',line=dict(color=BLUE,width=2),yaxis='y2')]); st.plotly_chart(styled(f,285,xaxis_title='Year',yaxis_title='Mt',yaxis2=dict(title='km',overlaying='y',side='right',showgrid=False),legend=dict(orientation='h',y=1.16)),use_container_width=True)
    st.subheader('Engineering summary'); st.dataframe(pd.DataFrame({'Metric':['Pore volume (million m³)','Final plume radius proxy (km)','Domain radius (km)','Pressure-limited rate proxy (Mt/year)','Maximum relative volume residual'],'Value':[f"{d['pore_volume']:.2f}",f"{d['plume'][-1]:.3f}",f"{d['domain_radius']:.3f}",f"{d['maxrate']:.3f}" if d['maxrate'] is not None else 'N/A',f"{max(d['closure']):.2e}"]}),hide_index=True,use_container_width=True)
elif page=='Uncertainty analysis':
    st.caption('48 reproducible uniform perturbations of permeability, porosity, thickness and compressibility. Sample exceedance is not a calibrated risk probability.')
    if st.button('Run uncertainty ensemble',type='primary'):
        with st.spinner('Solving ensemble…'): st.session_state.unc=(c.model_dump(),uncertain(c.model_dump()))
    saved=st.session_state.get('unc')
    if saved and saved[0]==c.model_dump():
        u=saved[1]; q=np.array(u['quantiles']); x=st.columns(3); x[0].metric('Median peak BHP',f'{q[1,0]:.2f} MPa'); x[1].metric('90th percentile peak BHP',f'{q[2,0]:.2f} MPa'); x[2].metric('Sample exceedance',f"{100*u['exceedance']:.1f}%"); a,b=st.columns(2)
        with a: st.plotly_chart(styled(go.Figure(go.Histogram(x=u['peaks'],marker_color=TEAL)),xaxis_title='Peak pressure (MPa)',yaxis_title='Count'),use_container_width=True)
        with b:
            cor=sorted(u['correlation'],key=lambda x:abs(x['value'])); st.plotly_chart(styled(go.Figure(go.Bar(x=[x['value'] for x in cor],y=[x['name'] for x in cor],orientation='h',marker_color=[TEAL if x['value']>=0 else AMBER for x in cor])),xaxis=dict(title='Pearson correlation with peak BHP',range=[-1,1])),use_container_width=True)
        st.dataframe(pd.DataFrame(q.T,index=['Peak BHP (MPa)','Capacity (Mt)','Plume radius (km)'],columns=['10th percentile','Median','90th percentile']),use_container_width=True)
    else: st.info('Run the ensemble for the current reservoir case.')
elif page=='Storage economics':
    cols=st.columns(3); cols[0].metric('NPV',f"${d['npv']:.2f} M"); cols[1].metric('Levelized storage cost',f"${d['levelized']:.2f}/t" if d['levelized'] is not None else 'N/A'); cols[2].metric('Discounted injected mass',f"{d['discounted_mass']:.2f} Mt")
    y=np.arange(c.injection+1); flows=np.r_[-c.capex,np.full(c.injection,(c.revenue-c.opex)*c.rate)/(1+c.discount/100)**y[1:]]; f=go.Figure([go.Bar(x=y,y=flows,name='Discounted cash flow',marker_color=[TEAL if x>=0 else AMBER for x in flows]),curve(y,np.cumsum(flows),'Cumulative NPV',BLUE)]); st.plotly_chart(styled(f,420,xaxis_title='Year',yaxis_title='USD million'),use_container_width=True); st.warning('Storage-only economics exclude capture, transport, closure, monitoring, tax and finance.')
else:
    st.metric('Maximum relative volume residual',f"{max(d['closure']):.2e}"); st.plotly_chart(styled(go.Figure(curve(d['time'],d['closure'],'Volume residual')),xaxis_title='Year',yaxis_title='Relative residual'),use_container_width=True)
    st.markdown('''**Methodology**\n\nImplicit finite-volume radial pressure diffusion with constant fluid mobility and compressibility; fixed open or no-flow outer boundary. Volumetric storage capacity uses area × net thickness × porosity × CO₂ density × efficiency. Plume radius uses a sharp-front cylindrical volume proxy.\n\n**Limitations**\n\nNo multiphase coupling, buoyancy, dissolution, mineral or residual trapping, geomechanics, leakage, field calibration or AI surrogate. No independent benchmark validation. Pressure thresholds are supplied by the user, not certified safe limits. Intended only for preliminary engineering exploration.''')
st.divider(); a,b=st.columns(2); frame=pd.DataFrame(dict(year=d['time'],bottomhole_pressure_MPa=d['bhp'],injected_mass_Mt=d['mass'],plume_radius_proxy_km=d['plume'],relative_volume_residual=d['closure'])); a.download_button('Export engineering CSV',frame.to_csv(index=False),'carbontwin_results.csv','text/csv',use_container_width=True); saved=st.session_state.get('unc'); b.download_button('Export complete case JSON',json.dumps(dict(inputs=c.model_dump(),results=d,uncertainty=saved[1] if saved and saved[0]==c.model_dump() else None),indent=2),'carbontwin_case.json','application/json',use_container_width=True)
