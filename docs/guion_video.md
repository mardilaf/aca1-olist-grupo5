# Guion del video de sustentación (meta: 4 min 30 s, máximo 5 min)

Formato sugerido: grabación de pantalla con voz (OBS, Loom o Teams), con la cara en un recuadro opcional. Cada integrante presenta un bloque de unos 50 segundos. Los tiempos son acumulados. Las secciones del póster corresponden al póster A3. El reparto es una propuesta: pueden intercambiar bloques.

| Bloque | Integrante |
|---|---|
| Presentación, problema y cierre | María Angélica Ardila Flórez |
| Datos e integración | Steven Alonso Barrera Nieves |
| EDA, limpieza y los 3 modelos | Manuela Giraldo Cano |
| Resultados | Mario Alejandro Evia Escalante |
| Demo en vivo de la app | Maryi Lissethe Rodríguez |

---

## 0:00 – 0:30 · Presentación y problema
**Pantalla:** encabezado del póster.
**María Angélica Ardila Flórez:**
"Somos María Angélica Ardila, Steven Barrera, Manuela Giraldo, Mario Evia y Maryi Rodríguez, el Grupo 5 del curso ESP325 de Aprendizaje Automático, en la Especialización en IA de la CUN. Nuestro proyecto responde una pregunta de CRM: ¿podemos saber, en el momento en que se entrega un pedido, si el cliente va a dejar una reseña de una o dos estrellas? Esa reseña llega cuando ya es tarde para actuar. Si la anticipamos, servicio al cliente puede contactarlo antes."

## 0:30 – 1:10 · Datos e integración
**Pantalla:** sección 3 del póster (arquitectura de datos) y luego la celda de `build_order_dataset` en el notebook.
**Steven Alonso Barrera Nieves:**
"Usamos el dataset público de Olist, un marketplace brasileño: nueve tablas relacionadas, con más de 1,5 millones de filas en total. Las unimos por pedido, producto, vendedor y código postal. Con la tabla de geolocalización calculamos la distancia entre cliente y vendedor. El resultado son 95 824 pedidos entregados con 31 variables. El 12,8 % de los clientes quedó insatisfecho, así que es un problema desbalanceado. No usamos el texto de la reseña, porque contiene la respuesta: eso sería fuga de información."

## 1:10 – 1:40 · EDA y limpieza
**Pantalla:** sección 4 del póster (hallazgo del EDA) o la sección 4 del notebook.
**Manuela Giraldo Cano:**
"El hallazgo principal del análisis exploratorio: cuando el pedido llega antes de lo prometido, entre el 9 y el 11 % queda insatisfecho; con más de cinco días de retraso, más del 70 %. En la limpieza revisamos duplicados, convertimos los tiempos negativos en faltantes, imputamos con mediana y moda dentro del pipeline, aplicamos log a las variables asimétricas, estandarizamos y codificamos las categóricas con one-hot."

## 1:40 – 2:30 · Los 3 modelos
**Pantalla:** sección 6 del póster y luego las celdas de entrenamiento.
**Manuela Giraldo Cano:**
"Comparamos tres familias de modelos. Primero, una Regresión Logística como línea base interpretable, con la regularización ajustada por validación cruzada. Segundo, LightGBM, un ensamble de gradient boosting que suma cientos de árboles, cada uno corrigiendo al anterior; sus hiperparámetros salieron de una búsqueda aleatoria. Tercero, una red neuronal MLP de tres capas ocultas, de 256, 128 y 64 neuronas, con ReLU, optimizador Adam y early stopping; probamos tres arquitecturas. Partimos los datos 70, 15 y 15 de forma estratificada, y en validación elegimos el umbral que maximiza F1."

## 2:30 – 3:20 · Resultados
**Pantalla:** sección 7 del póster (tabla, matriz de confusión y curva de ganancia) o la pestaña "Comparativa" de la app.
**Mario Alejandro Evia Escalante:**
"En el conjunto de prueba, con 14 374 pedidos que los modelos nunca vieron, gana LightGBM: PR-AUC de 0,478, casi cuatro veces la tasa base, ROC-AUC de 0,764 y especificidad de 0,961. No usamos la exactitud para decidir, porque un modelo que siempre dice 'satisfecho' ya tendría 87,2 %. La MLP queda segunda y tiene las probabilidades mejor calibradas. La Regresión Logística está apenas 1,5 puntos de ROC-AUC por debajo, señal de que el retraso domina el problema. Lo más importante para el negocio está en la curva de ganancia: si CRM llama solo al 10 % de pedidos con mayor riesgo, encuentra al 42 % de los clientes insatisfechos. Al azar encontraría solo al 10 %."

## 3:20 – 4:15 · Demo en vivo de la app
**Pantalla:** app de Streamlit en vivo.
**Maryi Lissethe Rodríguez:**
1. Pestaña **Simulador**: "Este es un pedido típico; los tres modelos dicen que el cliente quedará satisfecho." Mover **Días en tránsito** hasta que el retraso supere los 5 días: "Con siete días de retraso, los tres modelos alertan y la app sugiere contactar al cliente." Señalar el gráfico "¿Por qué este score?": "La app explica cada predicción: aquí se ve que el retraso es lo que más sube el riesgo."
2. Pestaña **Pedido real (prueba)**: elegir "Solo insatisfechos reales" y pulsar el dado: "Aquí probamos pedidos reales con su reseña verdadera."
3. Pestaña **Comparativa**: mostrarla en 5 segundos.

## 4:15 – 4:35 · Cierre
**María Angélica Ardila Flórez:**
"En conclusión, recomendamos desplegar LightGBM, prometer fechas de entrega realistas y vigilar los pedidos que se reparten entre varios vendedores. Revisamos el desempeño por región: la precisión de las alertas es similar en todas, y el modelo debe usarse solo para contactar al cliente, con supervisión humana. Como trabajo futuro planteamos validación temporal, calibración y guardar las predicciones en una base de datos SQL. Los enlaces al repositorio y a la app están en el póster. Gracias."

---
**Lista de verificación antes de grabar:** la app ya desplegada en Streamlit Cloud (la primera carga tarda), el notebook abierto con salidas, el póster en pantalla completa y un cronómetro a la vista. Ensayen una vez: el criterio exige estrictamente 3 a 5 minutos.
