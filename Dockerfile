# ==========================================
# Stage 1: Build Stage (Dependency Builder)
# ==========================================
FROM python:3.11-slim AS builder

WORKDIR /build

# Install build tools if needed for compiling packages
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc \
    python3-dev \
    && rm -rf /var/lib/apt/lists/*

# Create virtual environment for clean separation
RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

# Install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt


# ==========================================
# Stage 2: Final Runtime Stage (Lean & Secure)
# ==========================================
FROM python:3.11-slim AS runner

# Environment settings
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/opt/venv/bin:$PATH"

WORKDIR /app

# Install ONLY runtime dependencies (FFmpeg for media processing & curl for healthcheck)
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    curl \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/*

# Copy pre-built virtual environment from builder stage
COPY --from=builder /opt/venv /opt/venv

# Create a non-root application user for container security
RUN groupadd -g 10001 appgroup && \
    useradd -u 10001 -g appgroup -s /bin/sh -m appuser

# Copy application source code
COPY --chown=appuser:appgroup . .

# Ensure runtime directories exist with correct permissions
RUN mkdir -p /app/temp /app/output && \
    chown -R appuser:appgroup /app/temp /app/output

# Switch to non-root user
USER appuser

# Expose web service port
EXPOSE 8000

# Health check
HEALTHCHECK --interval=30s --timeout=5s --start-period=5s --retries=3 \
    CMD curl -f http://localhost:8000/ || exit 1

# Start the application
CMD ["python", "app.py", "--host", "0.0.0.0", "--port", "8000"]
