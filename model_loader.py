
import os
import time
import shutil
import requests
import logging

from pathlib import Path
from functools import lru_cache
from threading import Lock
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from langchain_community.chat_models import ChatLlamaCpp


# --------------------------------------------------
# Logging configuration
# --------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(name)s - %(message)s"
)

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)


# --------------------------------------------------
# Model configuration
# --------------------------------------------------

BASE_URL = (
    "https://media.githubusercontent.com/media/"
    "saisrivatsa123/Resume_parser/main"
)

MODEL_PARTS = [
    "resume-parser-f16.gguf.part-00",
    "resume-parser-f16.gguf.part-01"
]

MODEL_DIR = Path(
    os.getenv("MODEL_DIR", "./models")
)

MODEL_PATH = MODEL_DIR / "resume-parser-f16.gguf"

CHUNK_SIZE = 8 * 1024 * 1024

MAX_RETRIES = 3

model_lock = Lock()


# --------------------------------------------------
# HTTP session with automatic retries
# --------------------------------------------------

def create_http_session():

    retry_strategy = Retry(
        total=MAX_RETRIES,
        connect=MAX_RETRIES,
        read=MAX_RETRIES,
        backoff_factor=2,
        status_forcelist=[
            429,
            500,
            502,
            503,
            504
        ],
        allowed_methods=["GET", "HEAD"]
    )

    adapter = HTTPAdapter(
        max_retries=retry_strategy
    )

    session = requests.Session()

    session.mount("https://", adapter)
    session.mount("http://", adapter)

    return session


# --------------------------------------------------
# Validate GGUF file
# --------------------------------------------------

def validate_gguf(file_path):

    file_path = Path(file_path)

    if not file_path.is_file():
        return False

    if file_path.stat().st_size < 24:
        return False

    try:

        with open(file_path, "rb") as f:
            return f.read(4) == b"GGUF"

    except OSError:

        logger.exception(
            "Unable to validate GGUF file"
        )

        return False


# --------------------------------------------------
# Download individual model part
# --------------------------------------------------

def download_part(session, part, output):

    url = f"{BASE_URL}/{part}"

    start_position = output.tell()

    for attempt in range(1, MAX_RETRIES + 1):

        try:

            logger.info(
                "Fetching %s | Attempt %s/%s",
                part,
                attempt,
                MAX_RETRIES
            )

            logger.info("Download URL: %s", url)

            # Remove partially downloaded data
            # before retrying the current part.
            output.seek(start_position)
            output.truncate()

            start_time = time.monotonic()

            with session.get(
                url,
                stream=True,
                timeout=(30, 300),
                headers={
                    "Accept-Encoding": "identity"
                }
            ) as response:

                response.raise_for_status()

                total_size = int(
                    response.headers.get(
                        "Content-Length", 0
                    )
                )

                downloaded = 0
                last_logged = 0

                if total_size > 0:

                    logger.info(
                        "%s size: %.2f MB",
                        part,
                        total_size / 1024**2
                    )

                    free_space = shutil.disk_usage(
                        MODEL_DIR
                    ).free

                    if free_space < total_size:

                        raise OSError(
                            f"Insufficient disk space for {part}"
                        )

                for chunk in response.iter_content(
                    chunk_size=CHUNK_SIZE
                ):

                    if not chunk:
                        continue

                    output.write(chunk)

                    downloaded += len(chunk)

                    elapsed = max(
                        time.monotonic() - start_time,
                        0.001
                    )

                    speed = (
                        downloaded / 1024**2
                    ) / elapsed

                    # Log progress every 64 MB
                    if (
                        downloaded - last_logged
                        >= 64 * 1024**2
                        or (
                            total_size > 0
                            and downloaded >= total_size
                        )
                    ):

                        if total_size > 0:

                            progress = (
                                downloaded / total_size
                            ) * 100

                            logger.info(
                                "%s: %.2f / %.2f MB "
                                "(%.2f%%) | %.2f MB/s",
                                part,
                                downloaded / 1024**2,
                                total_size / 1024**2,
                                progress,
                                speed
                            )

                        else:

                            logger.info(
                                "%s: %.2f MB downloaded "
                                "| %.2f MB/s",
                                part,
                                downloaded / 1024**2,
                                speed
                            )

                        last_logged = downloaded

                if downloaded == 0:

                    raise ValueError(
                        f"Empty model part: {part}"
                    )

                if (
                    total_size > 0
                    and downloaded != total_size
                ):

                    raise ValueError(
                        f"Incomplete download for {part}. "
                        f"Expected {total_size} bytes, "
                        f"received {downloaded} bytes."
                    )

                logger.info(
                    "Successfully downloaded %s | %.2f MB",
                    part,
                    downloaded / 1024**2
                )

                return downloaded

        except Exception:

            logger.exception(
                "Failed to download %s on attempt %s/%s",
                part,
                attempt,
                MAX_RETRIES
            )

            if attempt == MAX_RETRIES:
                raise

            delay = 2 ** attempt

            logger.warning(
                "Retrying %s in %s seconds",
                part,
                delay
            )

            time.sleep(delay)


# --------------------------------------------------
# Download and combine GGUF model
# --------------------------------------------------

def ensure_model():

    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    logger.info(
        "Model directory: %s",
        MODEL_DIR.resolve()
    )

    logger.info(
        "Model path: %s",
        MODEL_PATH.resolve()
    )

    # Reuse an existing valid model
    if validate_gguf(MODEL_PATH):

        logger.info(
            "Using existing GGUF model | %.2f MB",
            MODEL_PATH.stat().st_size / 1024**2
        )

        return str(MODEL_PATH)

    if MODEL_PATH.exists():

        logger.warning(
            "Existing GGUF file is invalid. Removing it."
        )

        MODEL_PATH.unlink(missing_ok=True)

    temp_path = MODEL_PATH.with_suffix(".tmp")

    temp_path.unlink(missing_ok=True)

    total_downloaded = 0

    try:

        logger.info(
            "Starting GGUF model download"
        )

        with create_http_session() as session:

            with open(temp_path, "wb") as output:

                for part in MODEL_PARTS:

                    part_size = download_part(
                        session,
                        part,
                        output
                    )

                    total_downloaded += part_size

                output.flush()
                os.fsync(output.fileno())

        logger.info(
            "All model parts downloaded successfully"
        )

        actual_size = temp_path.stat().st_size

        if actual_size != total_downloaded:

            raise ValueError(
                "Combined model size mismatch. "
                f"Expected {total_downloaded} bytes, "
                f"found {actual_size} bytes."
            )

        if not validate_gguf(temp_path):

            raise ValueError(
                "Combined model has an invalid GGUF header"
            )

        os.replace(
            temp_path,
            MODEL_PATH
        )

        logger.info(
            "GGUF model combined successfully"
        )

        logger.info(
            "Final model size: %.2f MB (%.2f GB)",
            MODEL_PATH.stat().st_size / 1024**2,
            MODEL_PATH.stat().st_size / 1024**3
        )

        return str(MODEL_PATH)

    except Exception:

        logger.exception(
            "GGUF model download or reconstruction failed"
        )

        temp_path.unlink(missing_ok=True)

        raise


# --------------------------------------------------
# Initialize and cache custom LLM
# --------------------------------------------------

@lru_cache(maxsize=1)
def load_llm():

    logger.info(
        "Loading custom resume parsing model"
    )

    try:

        # Validate dependency before downloading
        try:

            import llama_cpp

            logger.info(
                "llama-cpp-python version: %s",
                getattr(
                    llama_cpp,
                    "__version__",
                    "Unknown"
                )
            )

        except ImportError as exc:

            raise ImportError(
                "llama-cpp-python is not installed. "
                "Add it to requirements.txt."
            ) from exc

        model_path = ensure_model()

        logger.info(
            "Initializing ChatLlamaCpp"
        )

        logger.info(
            "Inference device: CPU"
        )

        logger.info(
            "Context size: 4096 | Threads: 2"
        )

        start_time = time.monotonic()

        llm = ChatLlamaCpp(

            model_path=model_path,

            n_ctx=4096,
            n_threads=2,
            n_batch=256,
            n_gpu_layers=0,

            temperature=0.0,
            max_tokens=512,
            top_p=1.0,
            top_k=40,
            repeat_penalty=1.0,

            use_mmap=True,
            use_mlock=False,

            streaming=False,
            seed=42,
            verbose=False,

            model_kwargs={
                "chat_format": "chatml"
            }
        )

        elapsed = time.monotonic() - start_time

        logger.info(
            "Custom model loaded successfully in %.2f seconds",
            elapsed
        )

        return llm

    except Exception:

        logger.exception(
            "Custom LLM initialization failed"
        )

        raise


# --------------------------------------------------
# Thread-safe access to cached model
# --------------------------------------------------

def get_llm():

    with model_lock:

        return load_llm()
