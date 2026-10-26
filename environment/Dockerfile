FROM python:3.13-slim-bookworm
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends bash procps && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir numpy==2.3.2 scipy==1.16.1
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
COPY data/ /app/data/
COPY SCHEMA.md /app/SCHEMA.md
RUN mkdir -p /app/output
CMD ["sleep","infinity"]
