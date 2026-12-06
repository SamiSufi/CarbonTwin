"""CarbonTwin Streamlit frontend; shares the original numerical engine."""
import json
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components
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



def animated_view(c,d):
    payload={k:d[k] for k in ("time","bhp","mass","plume","domain_radius")}
    payload.update(injection=c.injection,rate=c.rate,limit=c.limit)
    html='<!doctype html><html><head><meta charset="utf-8"><style>\n*{box-sizing:border-box}body{margin:0;font:13px system-ui,sans-serif;color:#e8f3fa;background:transparent}.shell{background:#0a1725;border:1px solid #294353;border-radius:14px;overflow:hidden}.top{display:flex;justify-content:space-between;align-items:center;padding:17px 20px;border-bottom:1px solid #254052;gap:10px}.kicker{color:#65dfd3;letter-spacing:.15em;font-size:10px;font-weight:700}h2{font-size:20px;margin:5px 0 0}.status{color:#9ee8df;background:#153a40;padding:7px 10px;border-radius:5px;font-size:11px;white-space:nowrap}.workspace{display:grid;grid-template-columns:minmax(0,1fr) 210px}.view{position:relative;min-width:0;background:radial-gradient(ellipse at 55% 40%,#203a4c,#0a1725 75%)}canvas{width:100%;height:370px;display:block;touch-action:none;cursor:grab}canvas:active{cursor:grabbing}.viewnote{position:absolute;left:14px;bottom:12px;color:#b1c5d5;font-size:10px;pointer-events:none}.side{padding:16px;border-left:1px solid #254052;background:#0e2030}.metric{padding:10px 0;border-bottom:1px solid #254052}.metric small{color:#a9bfce;font-size:11px}.metric strong{display:block;font-size:24px;font-weight:600;letter-spacing:-.04em;margin:3px 0}.metric em{font-size:11px;font-style:normal;color:#a9bfce}.phase{font-size:12px;color:#6de3d6}.controls{padding:13px 18px 16px;border-top:1px solid #254052}.controlrow{display:flex;gap:12px;align-items:center;flex-wrap:wrap}button,select{font:inherit;color:#edf9fb;background:#1b3243;border:1px solid #3b596b;border-radius:6px;padding:9px 12px;cursor:pointer}#play{background:#0a817e;border-color:#23aca5;min-width:92px;font-weight:700}input{flex:1;min-width:100px;accent-color:#42d7c9}#year{min-width:70px;color:#e2f4f5;font-variant-numeric:tabular-nums}.legend{display:flex;gap:14px;flex-wrap:wrap;font-size:10px;color:#b1c5d5;margin-top:12px}.dot{width:8px;height:8px;display:inline-block;margin-right:5px;border-radius:2px}.scale{height:4px;background:#30475b;margin-top:12px;border-radius:3px;position:relative}.scale span{display:block;background:#42d7c9;height:4px;border-radius:3px}.foot{margin-top:9px;color:#9cb0bf;font-size:10px;line-height:1.45}@media(max-width:600px){.workspace{grid-template-columns:1fr}.side{display:grid;grid-template-columns:repeat(2,1fr);gap:8px;border-left:0;border-top:1px solid #254052}.metric strong{font-size:18px}canvas{height:320px}.status{white-space:normal}.viewnote{bottom:8px}}\n</style></head><body><div class="shell"><div class="top"><div><div class="kicker">CARBONTWIN / LIVE SUBSURFACE VIEW</div><h2>Watch CO₂ injection underground</h2></div><span class="status" id="phase">READY</span></div><div class="workspace"><div class="view"><canvas id="scene" aria-label="Animated isometric reservoir schematic"></canvas><div class="viewnote">DRAG TO ROTATE · SCHEMATIC CUTAWAY · VERTICAL EXAGGERATION</div></div><div class="side"><div class="kicker">SIMULATION TELEMETRY</div><div class="metric"><small>Elapsed time</small><strong id="yearMetric">0.0 yr</strong><em id="phaseText">Before injection</em></div><div class="metric"><small>Cumulative CO₂ injected</small><strong id="mass">0.00 Mt</strong></div><div class="metric"><small>Equivalent plume radius</small><strong id="radius">0.00 km</strong></div><div class="metric"><small>Calculated well pressure</small><strong id="pressure">–</strong><em id="limit">–</em></div></div></div><div class="controls"><div class="controlrow"><button id="play" aria-label="Play or pause animation">▶ Play</button><button id="reset">↺ Reset</button><input id="timeline" aria-label="Simulation year" type="range" min="0" max="100" step="0.1" value="0"><span id="year">0 / 100 yr</span><select id="speed" aria-label="Playback speed"><option value="1">1× speed</option><option value="2">2× speed</option><option value="0.5">0.5× speed</option></select></div><div class="scale"><span id="injectionBar"></span></div><div class="legend"><span><i class="dot" style="background:#42d7c9"></i>CO₂ volume proxy</span><span><i class="dot" style="background:#bb996d"></i>Saline reservoir</span><span><i class="dot" style="background:#758b9b"></i>Illustrative caprock</span><span><i class="dot" style="background:#f8d28a"></i>Injection well</span></div><div class="foot">Animation follows calculated cumulative mass and equivalent radial extent. Moving particles illustrate injection, not individual fluid trajectories. Annual pressure samples are shown at the latest completed year; no buoyant migration or trapping is modelled. The exposed reservoir is schematic; geometry is not a site-specific geological model.</div></div></div><script>\nconst D=__DATA__;const $=id=>document.getElementById(id),canvas=$(\'scene\'),ctx=canvas.getContext(\'2d\');let t=0,playing=false,angle=.65,last=0,drag=null,clock=0,W=0,H=0;const end=D.time.at(-1),R=D.domain_radius;const range=Math.max(R,D.plume.at(-1),.001);$(\'timeline\').max=end;$(\'injectionBar\').style.width=(100*D.injection/end)+\'%\';\nfunction resize(){const q=canvas.getBoundingClientRect(),d=Math.min(2,window.devicePixelRatio||1);W=q.width;H=q.height;canvas.width=Math.round(W*d);canvas.height=Math.round(H*d);ctx.setTransform(d,0,0,d,0,0)}new ResizeObserver(resize).observe(canvas);resize();\nfunction sample(y){const i=Math.min(Math.floor(y),D.time.length-1),j=Math.min(i+1,D.time.length-1),f=y-i;const mass=D.mass[i]+f*(D.mass[j]-D.mass[i]);const radius=D.mass.at(-1)>0?D.plume.at(-1)*Math.sqrt(mass/D.mass.at(-1)):0;return{mass,radius,p:D.bhp[i]}};\nfunction render(){const m=sample(t),active=t<D.injection&&D.rate>0;ctx.clearRect(0,0,W,H);const s=Math.min(W*.29,H*.32),cx=W*.49,cy=H*.56;function P(x,y,z){const a=x*Math.cos(angle)-y*Math.sin(angle),b=x*Math.sin(angle)+y*Math.cos(angle);return[cx+a*s,cy+b*s*.44-z*s*.85]};function poly(points,fill,stroke,width=1){ctx.beginPath();points.forEach((v,i)=>{const p=P(...v);i?ctx.lineTo(...p):ctx.moveTo(...p)});ctx.closePath();if(fill){ctx.fillStyle=fill;ctx.fill()}if(stroke){ctx.strokeStyle=stroke;ctx.lineWidth=width;ctx.stroke()}}function line(a,b,color,w=1){const p=P(...a),q=P(...b);ctx.beginPath();ctx.moveTo(...p);ctx.lineTo(...q);ctx.strokeStyle=color;ctx.lineWidth=w;ctx.stroke()}function text(str,x,y,color=\'#c6d9e5\',size=11){ctx.font=`${size}px system-ui`;ctx.fillStyle=color;ctx.fillText(str,x,y)}function ring(r,z,fill,stroke){let a=[];for(let i=0;i<100;i++){let q=i*Math.PI*2/100;a.push([r*Math.cos(q),r*Math.sin(q),z])}poly(a,fill,stroke,1.25)}\nconst L=R/range;const corners=[[-L,-L],[L,-L],[L,L],[-L,L]];const layers=[{top:0,bottom:-.30,col:[\'#92734d\',\'#b18d5c\']},{top:-.30,bottom:-.46,col:[\'#526070\',\'#687789\']},{top:-.46,bottom:-.57,col:[\'#3c4e5e\',\'#536473\']}];let faces=corners.map((a,i)=>({a,b:corners[(i+1)%4],i})).sort((a,b)=>((P(...a.a,0)[1]+P(...a.b,0)[1])-(P(...b.a,0)[1]+P(...b.b,0)[1])));for(const f of faces){for(const l of layers){poly([[...f.a,l.top],[...f.b,l.top],[...f.b,l.bottom],[...f.a,l.bottom]],l.col[f.i%2],\'#142b38\');for(let j=1;j<=2;j++){const z=l.top+(l.bottom-l.top)*j/3;line([...f.a,z],[...f.b,z],\'#ffffff12\')}}}poly(corners.map(a=>[...a,0]),\'#b79a70\',\'#e0bc86\');for(let i=-5;i<=5;i++){let q=i*L/5;line([q,-L,0],[q,L,0],\'#f4ddb42b\');line([-L,q,0],[L,q,0],\'#f4ddb42b\')}ring(L,.006,null,\'#ebd3ac88\');\n// Equivalent cylinder top on exposed section. No invented movement after injection.\nconst r=m.radius/range;if(r>0){ring(r,.018,\'#14c6b88c\',\'#a4fff3\');ring(r*.75,.020,null,\'#b4fff057\');ring(r*.5,.022,null,\'#d6fff766\');ring(r*.25,.024,null,\'#d6fff766\');}\n// Fixed caprock slab is schematic and offset behind the exposed reservoir to reveal the proxy.\nconst cap=[[-L,-L],[L,-L],[L,-L*.76],[-L,-L*.76]];poly(cap.map(a=>[...a,.09]),\'#8094a1\',\'#a5b7c0\');poly([[...cap[3],.09],[...cap[2],.09],[...cap[2],0],[...cap[3],0]],\'#596d7a\',\'#304858\');\nline([0,0,-.22],[0,0,1.25],\'#102b3d\',10);line([0,0,-.22],[0,0,1.25],\'#f5d59a\',4);const head=P(0,0,1.25);ctx.fillStyle=\'#f5d59a\';ctx.fillRect(head[0]-9,head[1]-5,18,8);line([0,0,1.25],[.19,0,1.25],\'#f5d59a\',4);line([0,0,1.25],[0,0,1.45],\'#d3e5ec\',2);\nif(active&&playing){for(let j=0;j<7;j++){const f=(clock*.0012+j/7)%1;const p=P(0,0,1.22-f*1.35);ctx.beginPath();ctx.arc(...p,3,0,Math.PI*2);ctx.fillStyle=\'#80fff0\';ctx.fill()}}const p=P(0,0,.02);ctx.beginPath();ctx.arc(...p,4,0,Math.PI*2);ctx.fillStyle=\'#d0fffa\';ctx.fill();\ntext(\'INJECTION WELL\',Math.min(W-105,head[0]+14),Math.max(16,head[1]-3),\'#f8d28a\',10);text(\'EXPOSED RESERVOIR\',12,24,\'#b0c7d4\',10);if(r>0){const v=P(r,0,.022);line([0,0,.03],[r,0,.03],\'#e0fff9\',1.2);text(m.radius.toFixed(2)+\' km\',Math.max(8,Math.min(W-65,v[0]+4)),v[1]-6,\'#d6fffb\',11)}\n$(\'mass\').textContent=m.mass.toFixed(2)+\' Mt\';$(\'radius\').textContent=m.radius.toFixed(2)+\' km\';$(\'pressure\').textContent=m.p.toFixed(2)+\' MPa\';$(\'limit\').textContent=\'Threshold: \'+D.limit.toFixed(2)+\' MPa\';$(\'pressure\').style.color=m.p>D.limit?\'#ffb2a9\':\'#e8f3fa\';$(\'yearMetric\').textContent=t.toFixed(1)+\' yr\';const phase=t===0?\'Before injection\':t<D.injection?\'Injection\':t===D.injection?\'End of injection\':\'Monitoring\';$(\'phase\').textContent=phase.toUpperCase();$(\'phaseText\').textContent=phase;$(\'timeline\').value=t;$(\'year\').textContent=t.toFixed(1)+\' / \'+end+\' yr\';}\nfunction tick(now){if(last&&playing){clock=now;const dt=Math.min(.1,(now-last)/1000),v=Number($(\'speed\').value);t=Math.min(end,t+dt*(t<D.injection?D.injection/13:Math.max(1,end-D.injection)/13)*v);if(t>=end){playing=false;sync()}}last=now;render();requestAnimationFrame(tick)}function sync(){$(\'play\').textContent=playing?\'❚❚ Pause\':\'▶ Play\'}$(\'play\').onclick=()=>{if(t>=end)t=0;playing=!playing;sync()};$(\'reset\').onclick=()=>{t=0;playing=false;sync()};$(\'timeline\').oninput=e=>{t=Number(e.target.value);playing=false;sync()};canvas.onpointerdown=e=>{drag=e.clientX;canvas.setPointerCapture(e.pointerId)};canvas.onpointermove=e=>{if(drag!==null){angle+=(e.clientX-drag)*.008;drag=e.clientX}};canvas.onpointerup=canvas.onpointercancel=()=>drag=null;requestAnimationFrame(tick);\n</script></body></html>\n'
    return html.replace("__DATA__",json.dumps(payload))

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
    st.caption('Research preview · v0.4 · Screening only')
c=Case(**st.session_state.inputs); d=solve(c.model_dump()); end=int(d['time'][-1])
st.markdown('<div class="ct-hero"><div class="eyebrow">CARBONTWIN / GEOLOGICAL STORAGE INTELLIGENCE</div><h1>Can this reservoir store your CO₂?</h1><p>Explore storage capacity, injection pressure and estimated plume extent before committing to detailed reservoir simulation.</p></div>',unsafe_allow_html=True)
st.caption(f"Synthetic screening case  •  {c.boundary.title()} boundary  •  {c.injection} years injection + {c.monitoring} years monitoring  •  Not a field-certified assessment")
if page=='Reservoir overview':
    components.html(animated_view(c,d),height=660,scrolling=False)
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
