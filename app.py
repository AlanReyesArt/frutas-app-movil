import os
import json
import numpy as np
import tensorflow as tf
from flask import Flask, request, render_template_string
from tensorflow.keras.models import load_model
from tensorflow.keras.applications.efficientnet import preprocess_input
from PIL import Image

# Configuración para que corra ligero en la nube
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'

app = Flask(__name__)

# --- CARGA DEL MODELO ---
print("Cargando modelo...")
try:
    # Cargamos el cerebro ganador
    model = load_model('modelo_final.h5', compile=False)
    
    # Cargamos las clases
    with open('clases.json', 'r') as f:
        class_indices = json.load(f)
    idx_to_class = {v: k for k, v in class_indices.items()}
    print("Modelo listo para la web.")
except Exception as e:
    print(f"Error cargando modelo: {e}")

# --- HTML PARA EL CELULAR ---
HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="es">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Clasificador UPAO</title>
    <style>
        body { font-family: 'Roboto', sans-serif; background: #f0f2f5; text-align: center; padding: 20px; margin: 0; }
        .container { background: white; max-width: 400px; margin: 0 auto; padding: 30px; border-radius: 20px; box-shadow: 0 10px 25px rgba(0,0,0,0.1); }
        h1 { color: #333; margin-bottom: 10px; }
        p { color: #666; }
        .btn { background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); color: white; padding: 15px 30px; border-radius: 50px; text-decoration: none; font-weight: bold; border: none; cursor: pointer; display: inline-block; margin-top: 20px; width: 100%; font-size: 16px; }
        input[type="file"] { margin: 20px 0; padding: 10px; border: 2px dashed #ddd; width: 85%; border-radius: 10px; }
        .result-box { margin-top: 25px; padding: 20px; border-radius: 15px; animation: popIn 0.5s ease; }
        .fresh { background: #d4edda; color: #155724; border: 2px solid #c3e6cb; }
        .rotten { background: #f8d7da; color: #721c24; border: 2px solid #f5c6cb; }
        @keyframes popIn { from { opacity: 0; transform: scale(0.8); } to { opacity: 1; transform: scale(1); } }
    </style>
</head>
<body>
    <div class="container">
        <h1>Detector AI</h1>
        <p>Sube una foto o usa tu cámara</p>
        
        <form action="/" method="post" enctype="multipart/form-data">
            <input type="file" name="file" accept="image/*" required>
            <br>
            <button type="submit" class="btn">🔍 Analizar Fruta</button>
        </form>

        {% if prediction %}
        <div class="result-box {{ style }}">
            <h2 style="margin:0">{{ status }}</h2>
            <p style="margin:5px 0 0 0; color: inherit;">{{ clase }}</p>
            <p style="font-size: 0.9em; opacity: 0.8;">Confianza: {{ conf }}%</p>
        </div>
        {% endif %}
    </div>
</body>
</html>
"""

@app.route('/', methods=['GET', 'POST'])
def home():
    prediction = False
    status = ""
    style = ""
    clase = ""
    conf = 0
    
    if request.method == 'POST':
        file = request.files['file']
        if file:
            try:
                # 1. Abrir imagen (PIL abre en RGB por defecto, no necesitamos convertir)
                img = Image.open(file.stream).convert('RGB')
                img = img.resize((224, 224))
                
                # 2. Preprocesar (LA CLAVE DEL 97%)
                x = np.array(img)
                x = np.expand_dims(x, axis=0)
                x = preprocess_input(x) 
                
                # 3. Predecir
                preds = model.predict(x)
                idx = np.argmax(preds)
                clase = idx_to_class.get(idx, "Desconocido")
                conf = round(float(np.max(preds)) * 100, 2)
                
                prediction = True
                
                # 4. Lógica de resultado
                if "Rotten" in clase:
                    status = "PODRIDO"
                    style = "rotten"
                else:
                    status = "FRESCO"
                    style = "fresh"
            except Exception as e:
                print(e)

    return render_template_string(HTML_TEMPLATE, prediction=prediction, status=status, style=style, clase=clase, conf=conf)

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000)