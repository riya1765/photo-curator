# The face search and the team page. Measuring photos (main.py, groups.py) needs PyTorch and is
# done on your own computer; the server only uses the results.
FROM python:3.12-slim-bookworm
RUN apt-get update && apt-get install -y --no-install-recommends libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements-server.txt .
RUN pip install --no-cache-dir -r requirements-server.txt
COPY curator ./curator
COPY guest.py team.py store.py guest.html team.html ./
RUN useradd --create-home app
USER app
ENV HOST=0.0.0.0 PHOTO_OUT=/data/output PYTHONUNBUFFERED=1
EXPOSE 8200
CMD ["python", "guest.py", "serve", "/data/photos"]
