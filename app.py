import streamlit as st
import pandas as pd
import joblib
import os

# Configuración de la página
st.set_page_config(
    page_title="Predicción de Adopción de Mascotas",
    page_icon="🐾",
    layout="centered"
)

# Estilo CSS personalizado con temática Rosa Claro y Pastel
st.html("""
    <style>
    /* Fondo principal y textos */
    .stApp {
        background-color: #FFF5F6;
    }
    
    /* Estilo para los contenedores y tarjetas */
    .main-card {
        background-color: #FFFFFF;
        padding: 30px;
        border-radius: 20px;
        box-shadow: 0 8px 24px rgba(244, 182, 194, 0.3);
        border: 2px solid #FAD1D8;
        margin-bottom: 25px;
    }
    
    /* Títulos e indicadores */
    h1, h2, h3 {
        color: #D14D72 !important;
        font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
        text-align: center;
    }
    
    /* Estilo del botón */
    .stButton>button {
        background-color: #F4B6C2 !important;
        color: white !important;
        border-radius: 25px !important;
        border: none !important;
        padding: 10px 25px !important;
        font-weight: bold !important;
        font-size: 16px !important;
        box-shadow: 0 4px 10px rgba(244, 182, 194, 0.4);
        transition: all 0.3s ease;
        width: 100%;
    }
    .stButton>button:hover {
        background-color: #D14D72 !important;
        transform: translateY(-2px);
        box-shadow: 0 6px 15px rgba(209, 77, 114, 0.4);
    }
    
    /* Personalización de inputs */
    div[data-baseweb="select"] {
        border-color: #F4B6C2 !important;
    }
    </style>
""")

# Cargar el pipeline entrenado (preprocesamiento + modelo)
@st.cache_resource
def load_model():
    current_dir = os.path.dirname(os.path.abspath(__file__))
    model_path = os.path.join(current_dir, 'random_forest_model.joblib')
    return joblib.load(model_path)

try:
    model = load_model()
    model_loaded = True
except Exception as e:
    st.error(f"Error al cargar el modelo: {e}")
    model_loaded = False

if model_loaded:
    # Encabezado Principal de la App
    st.markdown("""
        <div class='main-card'>
            <h1>🐾 Predicción de la probabilidad de adopción de mascotas. 🌸</h1>
            <p style='text-align: center; color: #888; font-size: 16px;'>
                Estimación generada mediante un modelo de Aprendizaje Automático de tipo <strong>Random Forest</strong>.
            </p>
        </div>
    """, unsafe_allowed_html=True)
    
    # Formulario de entrada de datos dentro de una tarjeta estética
    st.markdown("""
        <div class='main-card'>
            <h3>Ingrese los datos de las mascotas</h3>
            <p style='text-align: center; color: #888; font-size: 14px;'>
                Complete las características de la mascota para calcular su probabilidad de adopción.
            </p>
    """, unsafe_allowed_html=True)
    
    col1, col2 = st.columns(2)
    
    with col1:
        pet_type = st.selectbox("Tipo de Mascota", ["Dog", "Cat", "Bird", "Rabbit"])
        age_months = st.slider("Edad (Meses)", min_value=1, max_value=180, value=24)
        size = st.selectbox("Tamaño de la Mascota", ["Small", "Medium", "Large"])
        
    with col2:
        vaccinated = st.selectbox("¿Está Vacunado(a)?", ["Sí", "No"])
        health_condition = st.selectbox("Estado de Salud", ["Saludable", "Con condición médica"])
    
    st.markdown("</div>", unsafe_allow_html=True)
    
    # Conversión de las entradas para el modelo
    vacc_val = 1 if vaccinated == "Sí" else 0
    health_val = 1 if health_condition == "Con condición médica" else 0
    
    # Crear DataFrame con los mismos nombres de columnas que el modelo espera
    input_data = pd.DataFrame({
        'PetType': [pet_type],
        'AgeMonths': [age_months],
        'Size': [size],
        'Vaccinated': [vacc_val],
        'HealthCondition': [health_val]
    })
    
    # Botón de Predicción
    if st.button("✨ Calcular Probabilidad de Adopción ✨"):
        st.markdown("<div class='main-card'>", unsafe_allowed_html=True)
        
        # Realizar predicciones usando el pipeline
        prediction = model.predict(input_data)[0]
        probability = model.predict_proba(input_data)[0][1]
        
        # Mostrar resultados con estilo pastel
        st.markdown("<h3>Resultados del Análisis</h3>", unsafe_allow_html=True)
        
        # Barra de progreso estética
        st.write(f"**Probabilidad estimada de adopción:** {probability:.2%}")
        st.progress(float(probability))
        
        if prediction == 1:
            st.balloons()
            st.markdown("""
                <div style='background-color: #E2F5ED; padding: 15px; border-radius: 12px; border: 1px solid #A3E2C9; text-align: center; color: #1E6B4B; margin-top: 15px;'>
                    <strong>¡Fantásticas noticias! 🎉</strong><br>
                    Esta mascota tiene una <strong>Alta probabilidad de ser adoptada rápidamente</strong>.
                </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown("""
                <div style='background-color: #FFF0F2; padding: 15px; border-radius: 12px; border: 1px solid #FAD1D8; text-align: center; color: #D14D72; margin-top: 15px;'>
                    <strong>Atención y apoyo extra requerido 💖</strong><br>
                    Esta mascota tiene una <strong>Baja probabilidad de adopción</strong> bajo las condiciones actuales. 
                    ¡Considera mejorar su perfil o promoverla más activamente!
                </div>
            """, unsafe_allow_html=True)
            
        st.markdown("</div>", unsafe_allow_html=True)
