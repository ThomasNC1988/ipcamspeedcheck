FROM python:3.12-slim

WORKDIR /app

RUN apt-get update && apt-get install -y \
    libgl1-mesa-glx \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY speed_tracker.py .

CMD ["python", "-u", "speed_tracker.py"] 
# The -u flag forces Python to print to the console immediately, which is vital for reading Docker logs in real-time.