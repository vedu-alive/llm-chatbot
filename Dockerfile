FROM python:3.12-slim

# Node.js for the filesystem MCP server
RUN apt-get update \
    && apt-get install -y --no-install-recommends nodejs npm \
    && rm -rf /var/lib/apt/lists/*

# Hugging Face Spaces runs containers as uid 1000
RUN useradd -m -u 1000 user
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    NPM_CONFIG_PREFIX=/home/user/.local \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/home/user/.cache/huggingface
WORKDIR /home/user/app
USER user

# CPU-only torch keeps the image a few GB smaller
RUN pip install --no-cache-dir --user torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
COPY --chown=user requirements.txt .
RUN pip install --no-cache-dir --user -r requirements.txt

# Pre-install MCP servers so nothing is downloaded at runtime
# (uv tool keeps them in their own environments, away from the app's dependencies)
RUN pip install --no-cache-dir --user uv \
    && uv tool install mcp-server-fetch \
    && uv tool install mcp-server-time \
    && npm install -g @modelcontextprotocol/server-filesystem

# Bake the embedding model into the image so the first PDF upload is fast
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')"

COPY --chown=user . .

ENV DEMO_MODE=true \
    MAX_MESSAGES_PER_SESSION=25 \
    CHECKPOINT_DB_PATH=/home/user/app/data/chatbot.db \
    MCP_SANDBOX_DIR=/tmp/mcp-sandbox

EXPOSE 7860

# XSRF/CORS off: Spaces serve the app inside an iframe, which otherwise breaks st.file_uploader
CMD ["streamlit", "run", "chatbot_frontend.py", \
     "--server.port=7860", "--server.address=0.0.0.0", "--server.headless=true", \
     "--server.enableXsrfProtection=false", "--server.enableCORS=false", \
     "--browser.gatherUsageStats=false"]
