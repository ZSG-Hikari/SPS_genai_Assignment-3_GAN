import base64, io, torch
from PIL import Image
from pathlib import Path
from fastapi import FastAPI, HTTPException
from .schemas import GenerateRequest, GenerateResponse, HealthResponse
from src.models import Generator

app = FastAPI(title="MNIST-GAN API", version="1.0")

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
CKPT = Path("checkpoints/G_mnist.pth")
G = None

def _load_gen():
    global G
    if G is None:
        if not CKPT.exists():
            raise FileNotFoundError("Missing generator weights. Train first.")
        G = Generator(nz=100).to(DEVICE)
        G.load_state_dict(torch.load(CKPT, map_location=DEVICE))
        G.eval()
    return G

@app.get("/health", response_model=HealthResponse)
def health():
    return HealthResponse(status="ok", device=DEVICE, has_weights=CKPT.exists())

@app.post("/generate", response_model=GenerateResponse)
def generate(req: GenerateRequest):
    try:
        G = _load_gen()
    except FileNotFoundError as e:
        raise HTTPException(503, str(e))
    with torch.no_grad():
        z = torch.randn(req.n, 100, device=DEVICE)
        imgs = G(z).cpu()
    outs=[]
    for i in range(req.n):
        arr = ((imgs[i].clamp(-1,1)+1)*127.5).byte().squeeze(0).numpy()
        im = Image.fromarray(arr, mode="L")
        buf = io.BytesIO(); im.save(buf, format="PNG")
        outs.append(base64.b64encode(buf.getvalue()).decode("utf-8"))
    return GenerateResponse(images_base64=outs)
