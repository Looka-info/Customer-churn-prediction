# Deployment

Site: GitHub Pages, deploy from branch main, folder /docs.
App: `docker build -t churn . && docker run -p 8501:8501 churn`, or `streamlit run app.py`.
