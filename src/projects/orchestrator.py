import modal

from src.app import app
from src.projects.train import train_model
from src.projects.data_generator import create_data

image = (
    modal.Image.debian_slim()
    .pip_install("numpy")
)

with image.imports():
    import numpy as np

@app.function(image=image)
def run_all():
    print("Starting orchestration")
    proto_data = np.random.randn(10, 10)
    data = create_data.remote(proto_data)
    result = train_model.remote(data)
    print(f"Training result: {result}")

