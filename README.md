# ACA 1 · Predicción de insatisfacción del cliente en e-commerce (Olist)

**CUN · Especialización en Inteligencia Artificial · ESP325 - Aprendizaje Automático - G1** (Docente: Dr. Hamilton Rivera Flor)

**Grupo 5** · **Integrantes:** María Angélica Ardila Flórez · Steven Alonso Barrera Nieves · Manuela Giraldo Cano · Mario Alejandro Evia Escalante · Maryi Lissethe Rodríguez

¿Qué clientes dejarán una reseña de 1 o 2 estrellas? Se integran las 9 tablas del *Brazilian E-Commerce Public Dataset by Olist* (95 824 pedidos entregados) y se comparan tres modelos: **Regresión Logística**, **LightGBM** y una **red neuronal MLP**. El resultado se despliega en una app interactiva de **Streamlit**.

| Modelo | PR-AUC | ROC-AUC | F1 | Precisión | Recall | Especificidad | Exactitud |
|---|---|---|---|---|---|---|---|
| Regresión Logística | 0,411 | 0,749 | 0,451 | 0,514 | 0,402 | 0,944 | 0,875 |
| **LightGBM** | **0,478** | **0,764** | **0,467** | **0,594** | 0,385 | **0,961** | **0,888** |
| MLP (256-128-64) | 0,449 | 0,756 | 0,456 | 0,562 | 0,383 | 0,956 | 0,883 |

Evaluación en 14 374 pedidos de prueba. PR-AUC es la métrica principal por el desbalance de clases: un modelo que siempre predice "satisfecho" tendría 87,2 % de exactitud con recall 0. Contactando al 10 % de pedidos de mayor riesgo, LightGBM alcanza al **42 %** de los clientes insatisfechos; una selección aleatoria alcanzaría el 10 %.

**Explicabilidad y ética:** la app explica cada predicción con contribuciones TreeSHAP de LightGBM. El notebook revisa el desempeño por macrorregión de Brasil, donde la precisión de las alertas va de 0,50 a 0,62, e incluye pautas de uso responsable.

## Enlaces
- 🎥 Video de sustentación: https://youtu.be/fgAg0ig3viE
- 💻 App en Streamlit: https://aca1-olist-grupo5.streamlit.app/
- 📓 Repositorio: https://github.com/mardilaf/aca1-olist-grupo5
## Estructura
```
├── ACA1_Olist_Insatisfaccion.ipynb   # notebook: integración, EDA, 3 modelos, evaluación, explicabilidad y sesgo
├── app.py                            # app de Streamlit
├── requirements.txt
├── packages.txt                      # dependencia del sistema para LightGBM en Streamlit Cloud
├── src/features.py                   # integración multi-tabla y features (compartido notebook/app)
├── models/                           # modelos entrenados (.joblib), metadata.json y muestra de prueba
├── figures/                          # gráficos del notebook y capturas de la app
├── docs/                             # póster A3 (Cdigital), póster completo A1, guion del video y guía de publicación
├── data/raw/                         # se descarga automáticamente (no se versiona)
└── .streamlit/config.toml            # tema visual
```

## Reproducir
```bash
pip install -r requirements.txt
jupyter notebook ACA1_Olist_Insatisfaccion.ipynb   # descarga los datos, entrena y guarda models/
streamlit run app.py
```
El notebook descarga las 9 tablas desde el repositorio público oficial de Olist (`github.com/olist/work-at-olist-data`). Tarda unos 3 minutos en un portátil.

## Publicar (pasos para el equipo)
Guía detallada con solución de problemas: `docs/guia_publicacion.md`.

1. **GitHub:** crear un repositorio público, por ejemplo `aca1-olist`, y subir esta carpeta completa. La carpeta `data/raw/` está excluida en `.gitignore`.
2. **Streamlit Community Cloud** (share.streamlit.io): *Create app*, elegir el repositorio, rama `main` y archivo `app.py`. En *Advanced settings* seleccionar **Python 3.13**. Copiar la URL pública. Según la guía del curso, Hugging Face Spaces ya no admite apps de Streamlit en el plan gratuito.
3. **YouTube:** subir el video de 3 a 5 minutos como "Público" o "No listado" y copiar el enlace.
4. Pegar los tres enlaces en este README y en el póster, y comprobar que abren desde una ventana de incógnito.

## Referencias
- Ke, G., Meng, Q., Finley, T., Wang, T., Chen, W., Ma, W., Ye, Q., & Liu, T.-Y. (2017). LightGBM: A highly efficient gradient boosting decision tree. *Advances in Neural Information Processing Systems, 30*.
- Lundberg, S. M., Erion, G., Chen, H., DeGrave, A., Prutkin, J. M., Nair, B., Katz, R., Himmelfarb, J., Bansal, N., & Lee, S.-I. (2020). From local explanations to global understanding with explainable AI for trees. *Nature Machine Intelligence, 2*(1), 56-67. https://doi.org/10.1038/s42256-019-0138-9
- Olist. (2018). *Brazilian E-Commerce Public Dataset by Olist* [Conjunto de datos]. Kaggle. https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce
- Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, B., Grisel, O., Blondel, M., Prettenhofer, P., Weiss, R., Dubourg, V., Vanderplas, J., Passos, A., Cournapeau, D., Brucher, M., Perrot, M., & Duchesnay, É. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research, 12*, 2825-2830.
