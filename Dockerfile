FROM python:3.13-slim
WORKDIR /code

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app/ app/
COPY models/ models/           

USER 1000
EXPOSE 8000
CMD ["fastapi", "run", "app/main.py", "--port", "8000"]