import os
import joblib
import pandas as pd
import streamlit as st
import sys

#Tengo q agregar esto para que reconozca el src aunque ejecute el dashboard desde la carpeta dashboard.
#La otra opcion es ejecutar el dashboard desde la carpeta src. No sé que es mejor.
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.append(PROJECT_ROOT)

from src.prediction_service import predict_churn_df, get_expected_columns

#@lru_cache()

@st.cache_resource  #es lo mismo que cuando en api usabamaos @lru_cache() pero este decoro es particular de streamlit.
def load_model():
    """
    Carga el modelo entrenado (pipeline completo) desde la carpeta models.

    Uso de st.cache_resource para que se cargue una sola vez por sesión de usuario.
    """
    project_root = PROJECT_ROOT
    model_path = os.path.join(project_root, "models", "churn_model.joblib")

    if not os.path.exists(model_path):
        st.error(f"No se encontró el modelo en: {model_path}")
        st.stop()

    model = joblib.load(model_path)
    return model



#----------------------------- No uso la sig funcion, encontre que usar model.named_steps["preprocessor"].feature_names_in_ lo devuelve 
def get_column_names(model) -> list[str]: 
    """
    Obtiene los nombres de las columnas que el modelo espera como input.
    Asume que el modelo es un pipeline y obtiene los nombres del primer paso.
    """
    preprocessor = get_expected_columns(model)
    input_cols = []

    # Cada elemento de transformers_ es una tupla: (nombre, transformer, columnas)
    for name, transformer, cols in preprocessor.transformers_:          #name es 'cat' o 'num', transformer es el objeto que hace la transformacion (standard_sacler), cols son las columnas que usa ese transformer
        if cols is None or cols == "drop":
            continue
        # cols puede ser lista, array o similar
        input_cols.extend(list(cols))

    return input_cols


#-----------interfaz streamlit---------------------


#Recordar: las excepciones y depuracion o manejo de errores en los datos de entrada tengo que manejarlos en un archivo aparte, no en el dashboard.
#El dashboard solo se tiene que encagargar de lo visual y algun que otro agregrado (funcion de etiquetas).
def main():
    st.title("Dashboard de Predicción de Churn de Clientes")

    st.markdown("""
                Esta aplicación permite predecir la probabilidad de churn de clientes de telecomunicaciones. Ingrese un archivo CSV con las características de 
                los clientes para obtener los resultados de cada uno.
                """)
    model= load_model()

    st.header("1. Cargar Datos de Clientes")
    st.write("El archivo CSV debe contener las mismas características que el modelo espera.")

    expected_columns = model.named_steps["preprocessor"].feature_names_in_.tolist()
    
    with st.expander("Ver columnas esperadas"):
        st.write("El archivo CSV debe contener las siguientes columnas:")
        st.code(expected_columns)


    uploaded_file = st.file_uploader("Cargue un archivo CSV con las características de los clientes", type=["csv"])

    if uploaded_file is not None:
        try:
            df = pd.read_csv(uploaded_file)
            st.success("Archivo cargado correctamente.")
        except Exception as e:
            st.error(f"Error al leer el archivo CSV: {e}")
            st.stop()


        #Chequeamos que no contenga el churn column, si la tiene la eliminamos:
        if "Churn" in df.columns:
            df = df.drop(columns=["Churn"])
            st.info("La columna 'Churn' ha sido eliminada del archivo cargado.")


        st.subheader("Vista previa de los datos cargados")
        st.dataframe(df.head())

        st.header("2. Resultados de Predicción")

        if st.button("Predecir Churn"):
            try:
                results_df = predict_churn_df(df, model) #Agrega churn_probability, churn_prediction, risk_label
                results_df = results_df.rename(columns={
                    "churn_probability": "Probabilidad_de_Churn",
                    "churn_prediction": "Churn_Predicción",
                    "risk_label": "Nivel_de_Riesgo"
                })
            
            except ValueError as ve:
                st.error(f"Error en los datos de entrada: {ve}")
                st.stop()
            except Exception as e:
                st.error(f"Error al realizar las predicciones: {e}")
                st.stop()


            st.subheader("Resultados de la Predicción")
            st.dataframe(results_df)

            # Estadísticas resumen (MODIFICABLE, PUEDO AGREGAR MAS COSAS)
            st.subheader("Estadísticas Resumen")
            st.write(f"Porcentaje de clientes con predicción de churn: {results_df['Churn_Predicción'].mean() * 100:.2f}%")
            st.write("Distribución de niveles de riesgo:")
            st.bar_chart(results_df["Nivel_de_Riesgo"].value_counts())




    else:
        st.info("Todavia no se cargó ningun archivo.")



if __name__ == "__main__":
    main()






