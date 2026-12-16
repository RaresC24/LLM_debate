FROM python:3.12-slim-bookworm AS llama-build

RUN apt-get update \
    && apt-get install -y --no-install-recommends build-essential ca-certificates cmake git \
    && rm -rf /var/lib/apt/lists/*
RUN git clone --depth 1 --branch b6800 https://github.com/ggml-org/llama.cpp.git /opt/llama.cpp \
    && cmake -S /opt/llama.cpp -B /build -DCMAKE_BUILD_TYPE=Release \
        -DBUILD_SHARED_LIBS=OFF -DGGML_NATIVE=OFF -DLLAMA_CURL=OFF \
    && cmake --build /build --target llama-quantize --parallel 2

FROM python:3.12-slim-bookworm

ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 HF_HOME=/cache/huggingface PYTHONPATH=/workspace/src
RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates libgomp1 libstdc++6 \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /workspace
COPY --from=llama-build /build/bin/llama-quantize /usr/local/bin/llama-quantize
COPY --from=llama-build /opt/llama.cpp/convert_hf_to_gguf.py /opt/llama.cpp/
COPY --from=llama-build /opt/llama.cpp/gguf-py /opt/llama.cpp/gguf-py
COPY dev/sft/requirements.txt .
RUN python -m pip install --no-cache-dir torch==2.10.0+cu128 --index-url https://download.pytorch.org/whl/cu128 \
    && python -m pip install --no-cache-dir -r requirements.txt \
    && python -m pip check \
    && python /opt/llama.cpp/convert_hf_to_gguf.py --help >/dev/null
COPY src/arena/__init__.py src/arena/__init__.py
COPY src/arena/models/llm.py src/arena/models/llm.py
COPY src/arena/tuning/ src/arena/tuning/
