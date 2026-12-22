# Guía para publicar el repositorio y la app (Grupo 5 · ESP325)

Una sola persona del grupo hace todo el proceso con su cuenta de GitHub. Tiempo estimado: 20 a 30 minutos.

## Parte A · Preparar los archivos
1. Descomprimir `ACA1_Olist_repositorio.zip`. Queda la carpeta `aca1-olist` con 31 archivos (unos 7 MB; ninguno pasa de 2 MB, muy por debajo del límite de 25 MB de GitHub).
2. Comprobar que dentro están: `app.py`, `requirements.txt`, `packages.txt`, `README.md`, el notebook `.ipynb` y las carpetas `src`, `models`, `figures`, `docs` y `.streamlit`.

## Parte B · Crear el repositorio en GitHub
3. Entrar a github.com e iniciar sesión (o crear la cuenta en github.com/signup).
4. Arriba a la derecha: **+ → New repository**.
   - Repository name: `aca1-olist-grupo5`
   - Visibilidad: **Public** (obligatorio para Streamlit gratuito y para que el docente lo abra).
   - **No** marcar "Add a README" (ya tenemos uno).
   - Clic en **Create repository**.
5. En la página del repositorio vacío, clic en el enlace **uploading an existing file**.
6. Abrir la carpeta `aca1-olist` en el explorador, seleccionar **todo su contenido** (no la carpeta en sí) y arrastrarlo a la zona de carga. Chrome y Edge aceptan carpetas completas.
7. Esperar a que terminen de cargar todos los archivos. Abajo, en "Commit changes", escribir `Versión final ACA 1` y clic en **Commit changes**.
8. Revisar la página principal del repositorio: `app.py`, `requirements.txt` y `packages.txt` deben verse en la raíz, y las carpetas `src`, `models`, `figures` y `docs` deben aparecer.

### Si no aparece la carpeta `.streamlit`
Windows y macOS ocultan los archivos que empiezan con punto, y a veces no se suben. Si falta:
- **Add file → Create new file**.
- En el nombre escribir `.streamlit/config.toml` (la barra crea la carpeta).
- Pegar este contenido y hacer **Commit changes**:

```toml
[theme]
base = "light"
primaryColor = "#1A9E8F"
backgroundColor = "#FFFFFF"
secondaryBackgroundColor = "#F4F6F8"
textColor = "#2B2F36"
font = "sans serif"

[client]
toolbarMode = "viewer"
```

Sin este archivo la app funciona igual; solo cambia la paleta de colores. `.gitignore` es opcional.

## Parte C · Desplegar la app en Streamlit Community Cloud
9. Entrar a **share.streamlit.io** y elegir **Continue with GitHub**. Autorizar el acceso a los repositorios cuando lo pida.
10. Clic en **Create app** → **Deploy a public app from GitHub**.
11. Completar:
    - Repository: `TU-USUARIO/aca1-olist-grupo5`
    - Branch: `main`
    - Main file path: `app.py`
    - App URL: por ejemplo `aca1-olist-grupo5` (quedará `https://aca1-olist-grupo5.streamlit.app`)
12. Abrir **Advanced settings** y elegir **Python 3.13**, la misma versión con la que se entrenaron y probaron los modelos. **Esto no se puede cambiar después**: si se elige mal hay que borrar la app y volver a desplegarla.
13. Clic en **Deploy**. La primera instalación tarda de 3 a 5 minutos (LightGBM y scikit-learn son pesados). El registro de instalación se ve en el panel de la derecha.
14. Probar la app: las 4 pestañas, mover el control "Días en tránsito" y revisar que aparezca el gráfico "¿Por qué este score?".
15. Copiar la URL y abrirla en una ventana de incógnito para confirmar que es pública.

### Problemas frecuentes
| Síntoma en el registro | Solución |
|---|---|
| `No matching distribution found` o errores al instalar paquetes | La app quedó con otra versión de Python. Borrarla (**⋮ → Delete**) y desplegarla otra vez eligiendo Python 3.13 en Advanced settings. |
| `ModuleNotFoundError: No module named 'src'` | Falta la carpeta `src` (con `__init__.py` y `features.py`). Subirla. |
| `FileNotFoundError: models/...` | Falta la carpeta `models` o alguno de sus 5 archivos. Subirla. |
| `libgomp.so.1: cannot open shared object file` | Falta `packages.txt` en la raíz. Subirlo (contiene `libgomp1`). |
| "This app has gone to sleep due to inactivity" | Es normal en el plan gratuito. Pulsar **Yes, get this app back up!** y esperar un minuto. Abrirla antes de grabar el video y antes de entregar. |

## Parte D · Video y enlaces finales
16. Subir el video a YouTube como **No listado** (o Público) y copiar el enlace.
17. Editar el README en GitHub (ícono del lápiz) y pegar los enlaces en la sección "Enlaces".
18. Enviar a quien arma el póster: nombres completos de los integrantes y los 3 enlaces (app, repositorio y video). Con ellos se regenera el póster con botones clicables y código QR. Los enlaces al notebook y al póster completo se arman solos a partir del repositorio.
19. Subir a GitHub el póster final (reemplazando `docs/Poster_ACA1_Grupo5_A3.pdf`) y entregarlo en Cdigital.

## Fuentes
- GitHub Docs. *Adding a file to a repository*. https://docs.github.com/en/repositories/working-with-files/managing-files/adding-a-file-to-a-repository
- Streamlit Docs. *Deploy your app on Community Cloud*. https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy
- Streamlit Docs. *Upgrade your app's Python version on Community Cloud*. https://docs.streamlit.io/deploy/streamlit-community-cloud/manage-your-app/upgrade-python
- Streamlit Docs. *App dependencies for your Community Cloud app*. https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/app-dependencies
