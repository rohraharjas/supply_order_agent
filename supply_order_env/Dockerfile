FROM python:3.11-slim

WORKDIR /app

# Install dependencies
COPY /server/requirements.txt ./requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

# Copy environment code
COPY / ./supply_order_env/

# Set Python path so bare imports work in Docker
ENV PYTHONPATH="/app/supply_order_env:$PYTHONPATH"
ENV ENABLE_WEB_INTERFACE=true

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=5s --retries=3 \
    CMD python -c "import requests; requests.get('http://localhost:8000/health').raise_for_status()"

EXPOSE 8000
# CMD ["sh", "-c", "echo OPENAI_KEY=$OPENAI_API_KEY && python /app/supply_order_env/inference.py"]
CMD ["python", "-m", "uvicorn", "supply_order_env.server.app:app", "--host", "0.0.0.0", "--port", "8000"]