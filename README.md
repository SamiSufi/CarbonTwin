---
title: CarbonTwin
emoji: 🌐
colorFrom: blue
colorTo: green
sdk: docker
app_port: 7860
pinned: false
---
# CarbonTwin — Geological Storage Intelligence

Research-preview engineering screening application. Custom browser UI with interactive 3D Plotly workspace, Python/FastAPI backend, radial finite-volume pressure solver, volumetric capacity and plume proxies, uncertainty ensemble, storage-only economics and CSV/JSON exports.

## Deploy to Hugging Face
1. Sign in at https://huggingface.co/spaces and create a new public Space named `carbontwin`.
2. Select **Docker**, then **Blank** if offered.
3. Upload the **contents** of this directory (not the ZIP itself) to the Space repository, keeping `static/` and `tests/` intact. README.md, Dockerfile, app.py, engine.py and requirements.txt must be at repository root. Alternatively use Git to push the files.
4. The Docker build starts automatically. Open the App tab after the build succeeds. Your actual URL is assigned by Hugging Face.

## Run locally
```sh
python -m pip install -r requirements.txt
uvicorn app:app --host 0.0.0.0 --port 7860
```
Open http://localhost:7860. Docker is also supported: `docker build -t carbontwin .` and `docker run --rm -p 7860:7860 carbontwin`.

## Model boundaries
Synthetic example, not a field case. The axisymmetric radial pressure solver assumes constant mobility, density and total compressibility, no multiphase coupling, homogeneous rock and fixed open/closed boundaries. The sharp-front cylindrical plume proxy is calculated from injected mass, constant density, thickness, porosity and average saturation. It is held fixed after injection and does not simulate buoyancy, capillarity, residual/dissolution/mineral trapping or leakage. If plume radius exceeds domain radius, it is a warning, not a valid physical extrapolation. No AI surrogate, field calibration or independent validation is included. Pressure limits are user-specified, not geomechanical or regulatory constraints. The calculated pressure-limited rate is a linear screening proxy, not an operating recommendation. Economics exclude capture, transport, closure and monitoring, tax and finance. The uncertainty sample is illustrative and not a calibrated risk probability.

## Verification
Run `python -m pip install pytest` and `python -m pytest -q`. Tests check zero injection, volume closure, closed-domain analytical mean pressure, linear response, shut-in relaxation, radial grid convergence, economics and API. Further benchmark comparison (e.g. SPE11, MRST-co2lab) is needed before quantitative use on real projects.

Plotly.js is included as a vendored dependency for browser rendering without a CDN. Its bundled license header applies.
