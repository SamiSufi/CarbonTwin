"""CarbonTwin Streamlit frontend; shares the original numerical engine."""
import json
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from engine import Case, run, ensemble

st.set_page_config(page_title='CarbonTwin | Geological Storage Intelligence',page_icon='◈',layout='wide')
st.markdown('''<style>
.block-container{padding-top:2.6rem;padding-bottom:3rem;max-width:1440px}
[data-testid="stMetric"]{border:1px solid #94a3b850;border-radius:12px;padding:16px;min-height:116px}
[data-testid="stMetricValue"]{font-size:1.85rem;font-weight:650;letter-spacing:-.035em}
[data-testid="stMetricLabel"] p{font-size:.84rem}
h1,h2,h3{letter-spacing:-.035em} .brand{font-size:26px;font-weight:800;letter-spacing:-.045em}.brand span{color:#168b90}
.eyebrow{font-size:11px;letter-spacing:.14em;text-transform:uppercase;font-weight:650;opacity:.78}
.ct-hero{background:#142c42;color:#fff;padding:25px 28px;border-radius:14px;margin:0 0 18px;line-height:1.55}
.ct-hero h1{color:#fff;font-size:2rem;margin:7px 0 8px;padding:0}.ct-hero p{color:#d8e8ef;margin:0;max-width:850px}
.ct-hero .eyebrow{color:#9be0df;opacity:1}.ct-section{font-size:12px;font-weight:700;letter-spacing:.09em;text-transform:uppercase;opacity:.75;margin:8px 0}
</style>''',unsafe_allow_html=True)
TEAL='#087f82'; BLUE='#356bc6'; AMBER='#b87515'; FG='#243b50'

def styled(fig, height=340, **kw):
    fig.update_layout(template='plotly_white',paper_bgcolor='#ffffff',plot_bgcolor='#ffffff',font=dict(color=FG,size=12),margin=dict(l=60,r=38,t=35,b=80),height=height,**kw)
    fig.update_xaxes(gridcolor='#e2e8f0',zerolinecolor='#cbd5e1')
    fig.update_yaxes(gridcolor='#e2e8f0',zerolinecolor='#cbd5e1')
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
    return styled(f,510,showlegend=False,scene=dict(bgcolor='#ffffff',aspectmode='manual',aspectratio=dict(x=1,y=1,z=.48),xaxis=dict(title='X (km)',range=[-ext,ext]),yaxis=dict(title='Y (km)',range=[-ext,ext]),zaxis=dict(title='Relative Z (km)',range=[-h*1.2,max(h*.9,.04)]),camera=dict(eye=dict(x=1.5,y=1.5,z=.95))),uirevision='reservoir')

def cross_section(c,d,i):
    """Schematic section through the actual radial model; not a geological interpretation."""
    R=d['domain_radius']; r=d['plume'][i]; h=c.thickness
    ext=max(R,r)*1.15
    f=go.Figure()
    f.add_shape(type='rect',x0=-R,x1=R,y0=0,y1=h,fillcolor='#e8d7b9',line=dict(color='#b8a282',width=1),layer='below')
    f.add_shape(type='rect',x0=-R,x1=R,y0=h,y1=1.18*h,fillcolor='#64798b',line=dict(width=0),layer='below')
    if r>0:
        f.add_shape(type='rect',x0=-r,x1=r,y0=0,y1=h,fillcolor='rgba(8,127,130,0.67)',line=dict(color='#087f82',width=2),layer='below')
        f.add_annotation(x=0,y=.40*h,text='CO₂ extent proxy',showarrow=False,font=dict(color='#ffffff',size=12))
        f.add_annotation(x=r,y=.73*h,ax=50,ay=-25,text=f'{r:.2f} km radius',arrowcolor='#243b50',bgcolor='white',borderpad=4)
    f.add_trace(go.Scatter(x=[0,0],y=[1.36*h,.12*h],mode='lines',line=dict(color='#263b50',width=7),name='Injection well',hovertemplate='Injection well<extra></extra>'))
    f.add_annotation(x=0,y=1.36*h,text='Injection well',showarrow=False,yshift=9,font=dict(size=12,color=FG))
    f.add_annotation(x=-R*.96,y=1.09*h,text='Illustrative caprock',xanchor='left',showarrow=False,font=dict(color='white',size=11))
    f.add_annotation(x=-R*.96,y=.12*h,text='Saline reservoir',xanchor='left',showarrow=False,font=dict(color=FG,size=11),bgcolor='rgba(255,255,255,.8)')
    f.update_layout(showlegend=False,xaxis=dict(title='Distance from well (km)',range=[-ext,ext],zeroline=False),yaxis=dict(title='Height above reservoir base (m)',range=[-.12*h,1.62*h],zeroline=False),hovermode=False)
    return styled(f,350)

@st.cache_data(show_spinner=False,max_entries=32)
def solve(inputs): return run(Case(**inputs))
@st.cache_data(show_spinner=False,max_entries=16)
def uncertain(inputs): return ensemble(Case(**inputs))

if 'inputs' not in st.session_state: st.session_state.inputs=Case().model_dump()
current=Case(**st.session_state.inputs)
with st.sidebar:
    st.markdown('<div class="brand">CARBON<span>TWIN</span></div><div class="eyebrow">Geological storage intelligence</div>',unsafe_allow_html=True)
    st.divider(); page=st.radio('WORKSPACE',['Reservoir overview','Uncertainty analysis','Storage economics','Model assurance'],label_visibility='collapsed')
    st.divider(); st.caption('CASE INPUTS · EDIT THEN RUN')
    st.caption('Start with the sample reservoir or enter your own properties.')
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
        submitted=st.form_submit_button('Run analysis',type='primary',use_container_width=True)
    if submitted:
        try:
            c=Case(**params); solve(c.model_dump()); st.session_state.inputs=c.model_dump()
        except Exception as exc: st.error(str(exc))
    st.caption('Research preview · v0.3 · Screening only')
c=Case(**st.session_state.inputs); d=solve(c.model_dump()); end=int(d['time'][-1])
st.markdown('<div class="ct-hero"><div class="eyebrow">CARBONTWIN / GEOLOGICAL STORAGE INTELLIGENCE</div><h1>Can this reservoir store your CO₂?</h1><p>Explore storage capacity, injection pressure and estimated plume extent before committing to detailed reservoir simulation.</p></div>',unsafe_allow_html=True)
st.caption(f"Synthetic screening case  •  {c.boundary.title()} boundary  •  {c.injection} years injection + {c.monitoring} years monitoring  •  Not a field-certified assessment")
if page=='Reservoir overview':
    st.markdown('### 01 / Storage feasibility')
    st.write(f"The current plan injects **{c.rate:g} million tonnes per year** for **{c.injection} years** into a {c.thickness:g} m thick reservoir. Change the inputs on the left and select **Run analysis** to compare scenarios.")
    cols=st.columns(4)
    cols[0].metric('Planned injection',f"{d['total']:.2f} Mt",help='Total mass injected over the injection period.')
    cols[1].metric('Estimated capacity',f"{d['capacity']:.2f} Mt",help='Efficiency-adjusted volumetric estimate, not proven usable capacity.')
    cols[2].metric('Peak well pressure',f"{d['peak']:.2f} MPa",help='Maximum calculated bottomhole pressure during the run.')
    cols[3].metric('Pressure headroom',f"{d['margin']:.2f} MPa",help='User-entered pressure threshold minus peak bottomhole pressure.')
    flags=[label for ok,label in [(d['pressure_ok'],'pressure threshold'),(d['capacity_ok'],'estimated volumetric capacity'),(d['plume_ok'],'model domain')] if not ok]
    if flags: st.warning('Screening result: exceeds '+', '.join(flags)+'. Review the assumptions or revise the injection plan.')
    else: st.success('Screening result: within all three specified limits. This does not establish safe operation or geological containment.')
    st.markdown('### 02 / What happens underground?')
    st.caption('Choose a year to inspect injection progress. The simplified model does not calculate buoyant migration or trapping.')
    i=st.slider('Simulation year',0,end,min(c.injection,end),key=f'year_{end}_{c.injection}')
    phase='Injection' if i<c.injection else ('End of injection' if i==c.injection else 'Post-injection monitoring')
    t=st.columns(3); t[0].metric('Phase',phase); t[1].metric('Injected by selected year',f"{d['mass'][i]:.2f} Mt"); t[2].metric('Plume radius estimate',f"{d['plume'][i]:.2f} km")
    a,b=st.columns([1.1,1])
    with a:
        st.markdown('**Reservoir cross-section**')
        st.plotly_chart(cross_section(c,d,i),use_container_width=True,theme=None,config={'displaylogo':False})
        st.caption('Teal shows a sharp-front volume proxy at assumed uniform saturation; it is not a measured CO₂ plume. Vertical scale is exaggerated. Caprock is illustrative.')
    with b:
        st.markdown('**Injection pressure vs. limit**')
        f=go.Figure([curve(d['time'],d['bhp'],'Calculated well pressure'),go.Scatter(x=[0,end],y=[c.limit,c.limit],name='Entered threshold',line=dict(color=AMBER,width=2,dash='dash'))]); f.add_vline(x=c.injection,line_dash='dot',line_color='#64748b'); f.add_trace(go.Scatter(x=[i],y=[d['bhp'][i]],mode='markers',marker=dict(color=TEAL,size=10),name='Selected year'))
        st.plotly_chart(styled(f,350,xaxis_title='Year',yaxis_title='Bottomhole pressure (MPa)',legend=dict(orientation='h',y=-.26)),use_container_width=True,theme=None,config={'displaylogo':False})
        st.caption(f"At year {i}, calculated well pressure is {d['bhp'][i]:.2f} MPa. The entered threshold is {c.limit:.2f} MPa. The dotted vertical line marks the end of injection.")
    with st.expander('Explore interactive 3D model'):
        mode=st.radio('Display',['CO₂ plume proxy','Pressure buildup'],horizontal=True)
        st.plotly_chart(scene(c,d,i,mode),use_container_width=True,theme=None,config={'displaylogo':False}); st.caption('Rotate and zoom. Radial geometry and vertical exaggeration; no geological heterogeneity or post-injection plume migration.')
    st.markdown('### 03 / Engineering results')
    a,b=st.columns(2)
    with a:
        st.markdown('**Cumulative injected CO₂**'); st.plotly_chart(styled(go.Figure(curve(d['time'],d['mass'],'Injected mass')),300,xaxis_title='Year',yaxis_title='Mass (Mt)',showlegend=False),use_container_width=True,theme=None,config={'displaylogo':False})
    with b:
        st.markdown('**Estimated plume radius**'); st.plotly_chart(styled(go.Figure(curve(d['time'],d['plume'],'Plume radius proxy',BLUE)),300,xaxis_title='Year',yaxis_title='Radius (km)',showlegend=False),use_container_width=True,theme=None,config={'displaylogo':False})
    st.dataframe(pd.DataFrame({'Metric':['Pore volume (million m³)','Final plume radius proxy (km)','Domain radius (km)','Pressure-limited rate proxy (Mt/year)','Maximum relative volume residual'],'Value':[f"{d['pore_volume']:.2f}",f"{d['plume'][-1]:.3f}",f"{d['domain_radius']:.3f}",f"{d['maxrate']:.3f}" if d['maxrate'] is not None else 'N/A',f"{max(d['closure']):.2e}"]}),hide_index=True,use_container_width=True)
    with st.expander('How to interpret this study'):
        st.markdown('**Capacity:** a preliminary estimate from reservoir volume and storage efficiency. **Pressure:** a radial single-phase diffusion calculation using fixed mobility. **Plume:** an equivalent cylindrical volume estimate, not a multiphase prediction. Try lower permeability, a higher injection rate, or a closed outer boundary and compare the change in pressure. See Model assurance for limitations.')
elif page=='Uncertainty analysis':
    st.header('Uncertainty analysis')
    st.write('Explore how uncertain rock properties affect the predicted pressure and capacity.')
    st.caption('48 reproducible uniform perturbations of permeability, porosity, thickness and compressibility. Sample exceedance is not a calibrated risk probability.')
    if st.button('Run uncertainty ensemble',type='primary'):
        with st.spinner('Solving ensemble…'): st.session_state.unc=(c.model_dump(),uncertain(c.model_dump()))
    saved=st.session_state.get('unc')
    if saved and saved[0]==c.model_dump():
        u=saved[1]; q=np.array(u['quantiles']); x=st.columns(3); x[0].metric('Median peak BHP',f'{q[1,0]:.2f} MPa'); x[1].metric('90th percentile peak BHP',f'{q[2,0]:.2f} MPa'); x[2].metric('Sample exceedance',f"{100*u['exceedance']:.1f}%"); a,b=st.columns(2)
        with a: st.plotly_chart(styled(go.Figure(go.Histogram(x=u['peaks'],marker_color=TEAL)),xaxis_title='Peak pressure (MPa)',yaxis_title='Count'),use_container_width=True,theme=None)
        with b:
            cor=sorted(u['correlation'],key=lambda x:abs(x['value'])); st.plotly_chart(styled(go.Figure(go.Bar(x=[x['value'] for x in cor],y=[x['name'] for x in cor],orientation='h',marker_color=[TEAL if x['value']>=0 else AMBER for x in cor])),xaxis=dict(title='Pearson correlation with peak BHP',range=[-1,1])),use_container_width=True,theme=None)
        st.dataframe(pd.DataFrame(q.T,index=['Peak BHP (MPa)','Capacity (Mt)','Plume radius (km)'],columns=['10th percentile','Median','90th percentile']),use_container_width=True)
    else: st.info('Run the ensemble for the current reservoir case.')
elif page=='Storage economics':
    st.header('Storage economics')
    st.write('Estimate the discounted cost and value of the selected injection plan.')
    cols=st.columns(3); cols[0].metric('NPV',f"${d['npv']:.2f} M"); cols[1].metric('Levelized storage cost',f"${d['levelized']:.2f}/t" if d['levelized'] is not None else 'N/A'); cols[2].metric('Discounted injected mass',f"{d['discounted_mass']:.2f} Mt")
    y=np.arange(c.injection+1); flows=np.r_[-c.capex,np.full(c.injection,(c.revenue-c.opex)*c.rate)/(1+c.discount/100)**y[1:]]; f=go.Figure([go.Bar(x=y,y=flows,name='Discounted cash flow',marker_color=[TEAL if x>=0 else AMBER for x in flows]),curve(y,np.cumsum(flows),'Cumulative NPV',BLUE)]); st.plotly_chart(styled(f,420,xaxis_title='Year',yaxis_title='USD million'),use_container_width=True,theme=None); st.warning('Storage-only economics exclude capture, transport, closure, monitoring, tax and finance.')
else:
    st.header('Model assurance')
    st.metric('Maximum relative volume residual',f"{max(d['closure']):.2e}"); st.plotly_chart(styled(go.Figure(curve(d['time'],d['closure'],'Volume residual')),xaxis_title='Year',yaxis_title='Relative residual'),use_container_width=True,theme=None)
    st.markdown('''**Methodology**\n\nImplicit finite-volume radial pressure diffusion with constant fluid mobility and compressibility; fixed open or no-flow outer boundary. Volumetric storage capacity uses area × net thickness × porosity × CO₂ density × efficiency. Plume radius uses a sharp-front cylindrical volume proxy.\n\n**Limitations**\n\nNo multiphase coupling, buoyancy, dissolution, mineral or residual trapping, geomechanics, leakage, field calibration or AI surrogate. No independent benchmark validation. Pressure thresholds are supplied by the user, not certified safe limits. Intended only for preliminary engineering exploration.''')
st.divider(); a,b=st.columns(2); frame=pd.DataFrame(dict(year=d['time'],bottomhole_pressure_MPa=d['bhp'],injected_mass_Mt=d['mass'],plume_radius_proxy_km=d['plume'],relative_volume_residual=d['closure'])); a.download_button('Export engineering CSV',frame.to_csv(index=False),'carbontwin_results.csv','text/csv',use_container_width=True); saved=st.session_state.get('unc'); b.download_button('Export complete case JSON',json.dumps(dict(inputs=c.model_dump(),results=d,uncertainty=saved[1] if saved and saved[0]==c.model_dump() else None),indent=2),'carbontwin_case.json','application/json',use_container_width=True)
