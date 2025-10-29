import os, random, numpy as np, torch
from PIL import Image

def set_seed(seed=42):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)

def ensure_dir(path): os.makedirs(path, exist_ok=True)

def save_grid(imgs_bchw, path, ncol=8):
    import math
    b, c, h, w = imgs_bchw.shape
    rows = math.ceil(b / ncol)
    canvas = torch.ones(c, rows*h, ncol*w, device=imgs_bchw.device) * -1
    for i in range(b):
        r, cidx = divmod(i, ncol)
        canvas[:, r*h:(r+1)*h, cidx*w:(cidx+1)*w] = imgs_bchw[i]
    arr = ((canvas.clamp(-1,1) + 1) * 127.5).byte().permute(1,2,0).cpu().numpy()
    Image.fromarray(arr.squeeze(), mode="L").save(path)
