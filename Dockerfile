FROM python:3.11-slim

# Nicht als root laufen lassen; das Volume wird unten passend uebereignet.
RUN useradd --create-home --uid 1000 nemi

WORKDIR /app

# Requirements zuerst kopieren, damit der pip-Layer im Cache bleibt, solange
# sich die Abhaengigkeiten nicht aendern.
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r requirements.txt

# Nur das Paket. Tests, docs und das lokale Archiv bleiben draussen
# (siehe .dockerignore); das Dashboard liegt unter nemi/service/static und
# kommt hiermit automatisch mit.
COPY nemi/ ./nemi/

# Mountpoint fuer das Railway-Volume. Ohne dieses Volume ist das Archiv nach
# jedem Redeploy leer.
RUN mkdir -p /data && chown -R nemi:nemi /data /app
USER nemi

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONIOENCODING=utf-8 \
    NEMI_DB_PATH=/data/nemi.db

EXPOSE 8000

# Shell-Form (nicht die Array-Form), damit ${PORT} tatsaechlich expandiert wird.
# Railway injiziert den Port dynamisch und erwartet, dass die App darauf lauscht;
# in der Array-Form wuerde "${PORT}" als literaler String uebergeben.
#
# Ein einzelner Worker ist Absicht: auf dem 5-Euro-Plan ist Speicher die knappe
# Ressource, und jeder weitere Worker zoege pandas plus yfinance ein zweites Mal
# in den RAM. Zusaetzlich haelt der Scheduler prozessinternen Zustand — bei
# mehreren Workern liefe jeder Job mehrfach.
CMD uvicorn nemi.service.app:app --host 0.0.0.0 --port ${PORT:-8000} --workers 1
