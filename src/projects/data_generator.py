import modal

from src.app import app

image = (
    modal.Image.debian_slim()
    .pip_install("numpy")
)

with image.imports():
    import numpy as np

    from src.libs.process_data import multiply

@app.function(image=image, gpu='A10G')
def create_data(proto_data):
    print("Generating data from proto_data")
    data = multiply(proto_data)
    return data





