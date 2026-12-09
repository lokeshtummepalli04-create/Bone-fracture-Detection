from flask import Flask, render_template, request
import time
import base64
from ultralytics import YOLO
from PIL import Image
import numpy as np
import io

app = Flask(__name__,static_folder='static')

# Load your YOLO model
model = YOLO("best.pt")

@app.route('/', methods=['GET', 'POST'])
def index():
    input_image = None
    output_image = None
    status_message = "Waiting for input..."
    elapsed_time = 0.0

    if request.method == 'POST':
        file = request.files['image']
        if file:
            from time import time
            start_time = time()

            # Read the file into memory
            image_bytes = file.read()

            # Convert bytes to PIL Image
            pil_image = Image.open(io.BytesIO(image_bytes))

            # Convert PIL Image to numpy array (YOLO requires numpy)
            numpy_image = np.array(pil_image)

            # Perform YOLO inference
            results = model.predict(source=numpy_image, save=False, save_txt=False)

            # Process input image for display
            input_image = base64.b64encode(image_bytes).decode("utf-8")

            # Process output image for display
            result_image = Image.fromarray(results[0].plot())
            buffered = io.BytesIO()
            result_image.save(buffered, format="JPEG")
            output_image = base64.b64encode(buffered.getvalue()).decode("utf-8")
            
            elapsed_time = round(time() - start_time, 3)
            status_message = "Processing completed!"

    return render_template(
        'index.html',
        input_image=input_image,
        output_image=output_image,
        status_message=status_message,
        elapsed_time=elapsed_time
    )

if __name__ == "__main__":
    app.run(debug=True)
