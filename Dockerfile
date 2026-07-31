# Use the official Python 3.12 slim image
FROM python:3.12-slim

# Set the working directory inside the container
WORKDIR /app

# Copy the requirements file and install Python packages
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy the application script
COPY speed_tracker.py .

# Command to run the application (-u forces unbuffered output for logs)
CMD ["python", "-u", "speed_tracker.py"]
