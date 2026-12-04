FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_LINK_MODE=copy

WORKDIR /app

RUN pip install --no-cache-dir uv

COPY pyproject.toml README.md ./
COPY src ./src
COPY configs ./configs
COPY tests ./tests

RUN uv sync --extra dev

# Pre-generate deterministic synthetic train (600) + eval (200) splits
RUN uv run python -m tunix_reasoner.data.generator --output-dir data

CMD ["uv", "run", "python", "-m", "tunix_reasoner.eval.run_eval", "--config", "configs/gemma2_2b_grpo.yaml"]
