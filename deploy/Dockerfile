# Image for the demo service, load generator, chaos scheduler and feeder (all from the same package).
FROM python:3.12-slim

WORKDIR /app
COPY pyproject.toml ./
COPY src ./src
RUN pip install --no-cache-dir ".[sim]"

EXPOSE 9101
CMD ["python", "-m", "iew.sim.app", "--host", "0.0.0.0", "--port", "9101"]
