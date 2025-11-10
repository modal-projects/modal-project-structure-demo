import modal

from src.app import app

image = (
    modal.Image.debian_slim()
    .pip_install("torch")
    .pip_install("numpy")
)

with image.imports():
    import numpy as np

    from src.libs.process_data import multiply

@app.function(image=image, gpu='A10G')
def train_model(data):
    print("Training on data")
    print("done")
    return True


