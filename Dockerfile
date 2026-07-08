# -----------------------------------------------------------
# Dockerfile: packages the FastAPI sentiment analysis app
# -----------------------------------------------------------
# We use a slim official Python image to keep the image small.
FROM python:3.10-slim

# Set the working directory inside the container
WORKDIR /code

# Prevent Python from writing .pyc files and buffer output (nicer logs)
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

# Install system packages needed to build some Python libs (e.g. numpy)
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Copy only requirements first (Docker caches this layer so rebuilds
# are much faster when only your code changes, not dependencies)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Pre-download the NLTK stopwords so the container doesn't need
# internet access at runtime
RUN python -m nltk.downloader stopwords

# Copy the rest of the project (app code + trained model files)
COPY app/ ./app/
COPY model/ ./model/

# The API listens on port 8000
EXPOSE 8000

# Start the FastAPI server with uvicorn when the container runs
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
