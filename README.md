Quick Start

1️⃣ Activate virtual environment

.venv\Scripts\activate


2️⃣ Install dependencies

pip install .


3️⃣ Train the GAN model

python -m src.train


4️⃣ Run the FastAPI server

uvicorn api.main:app --host 127.0.0.1 --port 8000


5️⃣ Open the API docs
Go to 👉 http://127.0.0.1:8000/docs

🔹 Endpoints

GET /health → Check API status

POST /generate → Generate handwritten digits (returns base64 images)

🧪 Quick Visual Test

If you want to visually check your GAN output, use the existing test_api.py file in the project root.
Run your FastAPI server first, then in a new terminal run:

pip install requests
python test_api.py


A window will open showing one of your generated MNIST digits.