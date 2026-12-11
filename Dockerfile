FROM python:3.12-slim

# Node.js for the filesystem MCP server
RUN apt-get update \
    && apt-get install -y --no-install-recommends nodejs npm \
    && rm -rf /var/lib/apt/lists/*

# Run as an unprivileged user
RUN useradd -m -u 1000 user
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    NPM_CONFIG_PREFIX=/home/user/.local \
    PYTHONUNBUFFERED=1
WORKDIR /home/user/app
USER user

COPY --chown=user requirements.txt .
RUN pip install --no-cache-dir --user -r requirements.txt

# Pre-install the filesystem MCP server (fetch/time come from requirements.txt)
RUN npm install -g @modelcontextprotocol/server-filesystem

COPY --chown=user . .

ENV DEMO_MODE=true \
    MAX_MESSAGES_PER_SESSION=25 \
    CHECKPOINT_DB_PATH=/home/user/app/data/chatbot.db \
    MCP_SANDBOX_DIR=/tmp/mcp-sandbox

EXPOSE 7860

# XSRF/CORS off so st.file_uploader works when the app is embedded in an iframe
CMD ["streamlit", "run", "chatbot_frontend.py", \
     "--server.port=7860", "--server.address=0.0.0.0", "--server.headless=true", \
     "--server.enableXsrfProtection=false", "--server.enableCORS=false", \
     "--browser.gatherUsageStats=false"]
