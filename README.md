# 📈 Terminal Interactiva de Derivados: Black-Scholes-Merton & Griegas

Aplicación web en **Python + Streamlit + Plotly** que funciona como una terminal de derivados en tiempo real para valorar opciones europeas, visualizar superficies 3D de sensibilidad (Griegas) y comparar el modelo teórico contra cadenas de opciones reales descargadas vía `yfinance`.

## Características Principales
- **Motor Cuantitativo Vectorizado (`src/bsm_engine.py`):** Implementación de Black-Scholes-Merton con rendimiento por dividendos continuos ($q$) y cálculo analítico de $\Delta, \Gamma, \mathcal{V}, \Theta, ho$.
- **Datos en Vivo (`src/data_loader.py`):** Conexión a Yahoo Finance para precio spot, cadena de opciones, volatilidad histórica anualizada (252 días) y tasa libre de riesgo dinámica (`^IRX`).
- **Visualización Interactiva (`src/charts.py`):**
  - Superficies 3D y Mapas de Calor 2D de las Griegas frente a variaciones del precio Spot y el tiempo al vencimiento.
  - Comparación directa entre el precio teórico BSM y el precio real de mercado (Mid/Last).
  - Gráfico del *Volatility Smile / Skew*.

## Instalación y Ejecución Local

```bash
# 1. Crear entorno virtual (opcional pero recomendado)
python -m venv venv
source venv/bin/activate  # En Windows: venv\Scripts\activate

# 2. Instalar dependencias
pip install -r requirements.txt

# 3. Ejecutar pruebas unitarias (Paridad Put-Call)
pytest

# 4. Iniciar la aplicación
streamlit run app.py
```

## Despliegue Gratuito en Streamlit Community Cloud
1. Sube esta carpeta a un repositorio público en **GitHub**.
2. Ingresa a [share.streamlit.io](https://share.streamlit.io/) con tu cuenta de GitHub.
3. Haz clic en **New app**, selecciona tu repositorio, rama (`main`) y archivo principal (`app.py`).
4. Haz clic en **Deploy**.
