# Core image: text mood + Spotify search. For face/webcam mood, build with --build-arg WITH_FACE=1 (about 1.5 GB more).
FROM python:3.12-slim

ARG WITH_FACE=0
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app

COPY requirements.txt requirements-face.txt ./
RUN pip install --no-cache-dir -r requirements.txt \
 && if [ "$WITH_FACE" = "1" ]; then pip install --no-cache-dir -r requirements-face.txt; fi

COPY app ./app
COPY run.py ./
RUN useradd --create-home moodsync && chown -R moodsync /app
USER moodsync

EXPOSE 5000
HEALTHCHECK --interval=30s --timeout=5s CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:5000/health')"
CMD ["gunicorn", "app.main:create_app()", "--bind", "0.0.0.0:5000", "--workers", "2", "--timeout", "60"]