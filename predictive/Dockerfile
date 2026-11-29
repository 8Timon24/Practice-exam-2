FROM python:3.10-slim
WORKDIR /app
RUN pip install --no-cache-dir pandas scikit-learn
COPY model.py .
CMD ["python", "model.py"]