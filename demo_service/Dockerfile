FROM python:3.12-slim

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt

COPY src /app/src
COPY --from=books osuzhden-pozhiznenno.epub /app/book.epub

ENV EPUB_PATH=/app/book.epub \
    PYTHONPATH=/app/src \
    PYTHONUNBUFFERED=1 \
    GRADIO_ANALYTICS_ENABLED=false \
    FASTEMBED_CACHE_PATH=/tmp/fastembed

EXPOSE 8000

CMD ["uvicorn", "demo_service.main:app", "--host", "0.0.0.0", "--port", "8000"]
