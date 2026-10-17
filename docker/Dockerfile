FROM python:3.13-slim-trixie

RUN apt-get update \
 && apt-get install -y --no-install-recommends iproute2 iperf3 ethtool procps \
 && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:0.12.19 /uv /uvx /usr/local/bin/

WORKDIR /app
ENV UV_PROJECT_ENVIRONMENT=/opt/venv UV_LINK_MODE=copy PYTHONUNBUFFERED=1
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project
COPY fjord ./fjord
RUN uv sync --frozen --no-dev
ENV PATH=/opt/venv/bin:$PATH

COPY docker/shape.sh /usr/local/bin/shape
RUN chmod +x /usr/local/bin/shape
ENTRYPOINT ["shape"]
