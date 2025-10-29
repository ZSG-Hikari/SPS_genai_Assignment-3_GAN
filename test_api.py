import requests, base64, io
from PIL import Image

# Call your local API
resp = requests.post("http://127.0.0.1:8000/generate", json={"n": 8})
data = resp.json()

# Decode and show the first generated image
b64_img = data["images_base64"][0]
img_bytes = base64.b64decode(b64_img)
image = Image.open(io.BytesIO(img_bytes))
image.show()
