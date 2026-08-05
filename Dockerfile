FROM python:3.14-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PORT=8080 \
    STREAMLIT_SERVER_HEADLESS=true \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false \
    UV_NO_PROGRESS=1

WORKDIR /app

RUN pip install --no-cache-dir uv

COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --no-install-project

COPY app.py card_search.py model.py observability.py ./
COPY cards.db cards_v2.index cards_v2.mapping.json ./

EXPOSE 8080

CMD ["sh", "-c", "uv run streamlit run app.py --server.address 0.0.0.0 --server.port ${PORT:-8080} --server.headless true"]
