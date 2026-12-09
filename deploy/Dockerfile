# NISAR Flood Mapper on Cloud Run. CPU only: the app runs inference on 512x512
# chips one at a time, so a GPU would idle.
FROM --platform=linux/amd64 python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    NISAR_FLOOD_ROOT=/app

WORKDIR /app

# rasterio ships manylinux wheels with GDAL bundled, but that GDAL still links
# against libexpat at runtime and the slim image does not carry it.
RUN apt-get update \
 && apt-get install -y --no-install-recommends ca-certificates libexpat1 \
 && rm -rf /var/lib/apt/lists/*

# Dependencies first so the 700 MB of chips and checkpoints below do not
# invalidate the pip layer on every rebuild.
COPY requirements-app.txt .
RUN pip install --no-cache-dir -r requirements-app.txt

COPY src/ /app/src/
COPY configs/ /app/configs/
COPY reports/ /app/reports/
COPY docs/ /app/docs/
COPY data/ /app/data/
COPY runs/ /app/runs/

ENV PYTHONPATH=/app/src

# Cloud Run sets PORT and terminates TLS in front of the container, so Streamlit
# runs headless with its own XSRF and CORS checks off behind the proxy.
EXPOSE 8080
CMD exec streamlit run src/nisar_flood/app/streamlit_app.py \
      --server.port=${PORT:-8080} \
      --server.address=0.0.0.0 \
      --server.headless=true \
      --server.enableCORS=false \
      --server.enableXsrfProtection=false \
      --browser.gatherUsageStats=false
