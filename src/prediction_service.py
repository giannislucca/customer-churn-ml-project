import pandas as pd


def get_expected_columns(model) -> list[str]:
    """
    Devuelve los nombres de las columnas de entrada que el modelo espera.
    Usa el preprocessor del pipeline (ColumnTransformer).
    """
    preprocessor = model.named_steps["preprocessor"]

    

    return list(preprocessor.feature_names_in_)



def add_risk_label(prob_series, low: float = 0.33, high: float = 0.66):
    """
    Asigna una etiqueta de riesgo ('bajo', 'medio', 'alto')
    a partir de una serie de probabilidades de churn.
    """
    labels = []
    for p in prob_series:
        if p < low:
            labels.append("bajo")
        elif p < high:
            labels.append("medio")
        else:
            labels.append("alto")
    return labels


def predict_churn_df(df: pd.DataFrame, model) -> pd.DataFrame:
    """
    Valida el esquema del DataFrame y aplica el modelo de churn.
    Devuelve un DataFrame con columnas nuevas:
      - churn_probability
      - churn_prediction
      - risk_label
    """

    #Columnas esperadas por el modelo
    expected_cols = get_expected_columns(model)

    #Chequear que estén todas
    missing = [c for c in expected_cols if c not in df.columns] #god esto, en una linea
    if missing:
        raise ValueError(
            "El DataFrame de entrada no tiene todas las columnas requeridas: "
            + ", ".join(missing)
        )

    #Usar solo las columnas que el modelo espera. Esto me ahorra errores si vienen columnas extra.
    df_input = df[expected_cols].copy()

    # Predicciones
    proba = model.predict_proba(df_input)[:, 1]
    pred = model.predict(df_input).astype(int)

    #Armar DataFrame de salida (manteniendo columnas originales)
    results = df.copy()
    results["churn_probability"] = proba
    results["churn_prediction"] = pred
    results["risk_label"] = add_risk_label(results["churn_probability"])

    return results
