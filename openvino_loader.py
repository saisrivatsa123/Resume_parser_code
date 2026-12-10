"""OpenVINO-only GGUF loader for the Resume QA FastAPI application."""

import logging
import os
import tempfile
import time
from functools import lru_cache
from pathlib import Path

import openvino_genai as genai
import requests

logger = logging.getLogger(__name__)

BASE_URL = (
    "https://media.githubusercontent.com/media/"
    "saisrivatsa123/Resume_parser/main"
)
MODEL_NAME = "resume-parser-f16.gguf"
MODEL_PARTS = (f"{MODEL_NAME}.part-00", f"{MODEL_NAME}.part-01")
DEFAULT_MODEL_PATH = Path(__file__).resolve().parent / "models" / MODEL_NAME
# Basic sanity check for this known 2.88 GiB model (not a checksum).
MIN_MODEL_BYTES = int(2.8 * 1024**3)
MAX_NEW_TOKENS = 128


def valid_model(path: Path) -> bool:
    if not path.is_file() or path.stat().st_size < MIN_MODEL_BYTES:
        return False
    with path.open("rb") as f:
        return f.read(4) == b"GGUF"


def ensure_model() -> Path:
    path = Path(os.getenv("OPENVINO_MODEL_PATH") or DEFAULT_MODEL_PATH)
    path = path.expanduser().resolve()
    if valid_model(path):
        logger.info("Using existing GGUF: %s (%.2f MiB)", path,
                    path.stat().st_size / 1024**2)
        return path

    path.parent.mkdir(parents=True, exist_ok=True)
    # Write to a temporary file in the same directory; publish only on success.
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb", dir=path.parent, prefix=path.name + ".",
            suffix=".tmp", delete=False
        ) as output:
            temp_path = Path(output.name)
            for part in MODEL_PARTS:
                logger.info("Downloading %s from GitHub", part)
                downloaded = 0
                with requests.get(
                    f"{BASE_URL}/{part}", stream=True,
                    timeout=(30, 120), headers={"Accept-Encoding": "identity"}
                ) as response:
                    response.raise_for_status()
                    expected = int(response.headers.get("Content-Length") or 0)
                    for chunk in response.iter_content(chunk_size=8 * 1024**2):
                        if chunk:
                            output.write(chunk)
                            downloaded += len(chunk)
                    if not downloaded or (expected and downloaded != expected):
                        raise IOError(f"Incomplete download: {part}")
                logger.info("Downloaded %s: %.2f MiB", part, downloaded / 1024**2)
        # Close before rename, particularly important on Windows.
        if not valid_model(temp_path):
            raise ValueError("Downloaded file failed GGUF header/size validation")
        temp_path.replace(path)
        logger.info("Model saved to %s", path)
        return path
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)


def cpu_threads() -> int:
    available = (len(os.sched_getaffinity(0))
                 if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1))
    requested = int(os.getenv("OPENVINO_CPU_THREADS", "4"))
    if requested < 1:
        raise ValueError("OPENVINO_CPU_THREADS must be positive")
    return min(available, requested)


class OpenVINOModel:
    def __init__(self):
        model_path = ensure_model()
        threads = cpu_threads()
        properties = {"INFERENCE_NUM_THREADS": threads}
        # Leave unset for the default reader. Use FRONTEND for an explicit
        # experimental GGUF-reader test with a supported OpenVINO release.
        reader = os.getenv("OPENVINO_GGUF_READER", "").strip().upper()
        if reader:
            properties["GGUF_READER"] = reader
        logger.info("Initializing OpenVINO GenAI | CPU | threads=%d | reader=%s",
                    threads, reader or "default")
        start = time.perf_counter()
        self.pipe = genai.LLMPipeline(str(model_path), "CPU", **properties)
        logger.info("OpenVINO loaded in %.3fs", time.perf_counter() - start)

    def invoke(self, prompt_value) -> str:
        """Accept a LangChain ChatPromptValue, or a plain string for testing."""
        history = genai.ChatHistory()
        if isinstance(prompt_value, str):
            history.append({"role": "user", "content": prompt_value})
        else:
            roles = {"system": "system", "human": "user", "ai": "assistant"}
            for message in prompt_value.to_messages():
                if message.type not in roles or not isinstance(message.content, str):
                    raise ValueError("Only text system, human and AI messages are supported")
                history.append({"role": roles[message.type], "content": message.content})

        config = genai.GenerationConfig()
        config.max_new_tokens = MAX_NEW_TOKENS
        config.do_sample = False
        # A fresh history for each request; no shared conversational state.
        start = time.perf_counter()
        result = self.pipe.generate(history, config)
        answer = result.texts[0].strip()
        logger.info("OpenVINO inference: %.4fs", time.perf_counter() - start)
        metrics = getattr(result, "perf_metrics", None)
        if metrics is not None:
            try:
                logger.info("Input tokens=%s | Generated tokens=%s | TTFT=%.2f ms | Throughput=%.2f tokens/s",
                            metrics.get_num_input_tokens(), metrics.get_num_generated_tokens(),
                            metrics.get_ttft().mean, metrics.get_throughput().mean)
            except (AttributeError, TypeError, RuntimeError):
                logger.debug("Some performance metrics are unavailable", exc_info=True)
        return answer


@lru_cache(maxsize=1)
def get_llm() -> OpenVINOModel:
    """Reuse the loaded model in the existing single-worker FastAPI app."""
    return OpenVINOModel()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    model = get_llm()
    print(model.invoke(
        "Resume: The candidate knows Python, SQL and PySpark. "
        "Question: What are the candidate's technical skills? "
        "Answer only from the resume."
    ))
