"""
Proyecto: Modelamiento Econométrico y Riesgo Crediticio
Autor: Jahn Nefi Oscanoa Carranza
Descripción: Estimación econométrica (Logit) para predicción de default
             y optimización de liquidez en cartera bancaria.
"""

import numpy as np
import pandas as pd
import statsmodels.api as sm

# 1. Simulación de microdatos de clientes bancarios
np.random.seed(42)
n = 1000

ingreso = np.random.normal(3500, 800, n)
ratio_endeudamiento = np.random.uniform(0.1, 0.8, n)
score_crediticio = np.random.normal(650, 50, n)

# Probabilidad de incumplimiento (default)
z = -3.5 - 0.0008 * ingreso + 4.2 * ratio_endeudamiento - 0.005 * score_crediticio
prob_default = 1 / (1 + np.exp(-z))
default = (np.random.rand(n) < prob_default).astype(int)

df = pd.DataFrame({
    'ingreso': ingreso,
    'ratio_endeudamiento': ratio_endeudamiento,
    'score_crediticio': score_crediticio,
    'default': default
})

# 2. Estimación del Modelo Logit
X = sm.add_constant(df[['ingreso', 'ratio_endeudamiento', 'score_crediticio']])
y = df['default']

modelo_logit = sm.Logit(y, X).fit()

# 3. Reporte de Resultados
print("=== RESULTADOS DEL MODELO ECONOMÉTRICO (RIESGO DE CRÉDITO) ===")
print(modelo_logit.summary())
