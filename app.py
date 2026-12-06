from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pathlib import Path
from engine import Case,run,ensemble
app=FastAPI(title='CarbonTwin | Geological Storage Intelligence',version='0.1.0')
root=Path(__file__).parent
@app.get('/health')
def health(): return {'status':'ok'}
@app.post('/api/simulate')
def simulate(case:Case):
    try: return run(case)
    except ValueError as e: raise HTTPException(422,str(e))
@app.post('/api/uncertainty')
def uncertainty(case:Case): return ensemble(case)
@app.get('/')
def index(): return FileResponse(root/'static/index.html')
app.mount('/static',StaticFiles(directory=root/'static'),name='static')
