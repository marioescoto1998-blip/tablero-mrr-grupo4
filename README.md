# Tablero de mando · MRR Churn · Grupo 4 (Streamlit)

Proyecto final de Analítica de Marketing y el Consumidor (AN74202, UNITEC). Usa el **modelo congelado MRR-churn-GBT-v1.0** y no necesita credenciales ni Firestore: todo va dentro de esta carpeta.

## Modos del tablero (barra lateral)
1. **Proyecto (Fases I a VII):** recorrido por fase, con indicadores, gráficos y tablas de evidencia.
2. **Diagnóstico:** EDA multidimensional (histogramas, churn por categoría, Spearman y mapa de calor) y la limpieza aplicada.
3. **Benchmark de modelos:** curvas ROC de los 4 modelos y del modelo congelado, y una matriz de confusión con umbral ajustable y su costo en el P&L.
4. **Motor prescriptivo (simulador):** cambia el perfil, el segmento, el descuento, el éxito y el incentivo, y muestra la probabilidad y el CLV en tiempo real.
5. **Blind test (base nueva):** carga un CSV o Excel y entrega la predicción, el dinero en riesgo, el ROI, la estabilidad, la validación si el archivo trae Churn (con alerta de desviación mayor al 5 %) y la prescripción descargable.

## Ejecutar en la computadora
```
pip install -r requirements.txt
python -m streamlit run app.py
```

## Publicar en Streamlit Community Cloud (enlace activo)
1. Cree un repositorio **público** en GitHub, por ejemplo `tablero-mrr-grupo4`.
2. Suba **todo el contenido** de esta carpeta: `app.py`, `motor.py`, `requirements.txt`, `.streamlit/`, `datos/` y `modelo/`. En GitHub use *Add file → Upload files* y arrastre los archivos y carpetas.
3. Entre a https://share.streamlit.io con su cuenta de GitHub y elija *Create app → Deploy a public app from GitHub*.
4. Seleccione el repositorio, la rama `main` y el archivo principal `app.py`.
5. En *Advanced settings* elija **Python 3.12** y haga clic en **Deploy**. La primera vez tarda de 3 a 5 minutos.
6. Copie el enlace `https://<nombre>.streamlit.app`: ese es el enlace activo para el docente.

Si al desplegar aparece un error de `scikit-learn`, revise que `requirements.txt` conserve `scikit-learn==1.9.1`, porque es la versión con la que se congeló el modelo.
