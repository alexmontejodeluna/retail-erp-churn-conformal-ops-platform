FROM python:3.12-slim

WORKDIR /app
COPY requirements.txt pyproject.toml README.md LICENSE ./
COPY src ./src
COPY results ./results
COPY assets ./assets
COPY docs ./docs
COPY examples ./examples

RUN python -m pip install --no-cache-dir --upgrade pip \
 && pip install --no-cache-dir -r requirements.txt \
 && pip install --no-cache-dir --no-deps -e .

EXPOSE 8000
CMD ["uvicorn", "retail_erp_ai.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
