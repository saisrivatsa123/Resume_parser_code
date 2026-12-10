import os
import time
import requests
import platform
import statistics
from pathlib import Path
import openvino as ov
import openvino_genai as genai

# --------------------------------------------------
# Configuration
# --------------------------------------------------
BASE_URL = (
   "https://media.githubusercontent.com/media/"
   "saisrivatsa123/Resume_parser/main"
)
MODEL_DIR = Path(__file__).resolve().parent / "models"
MODEL_PATH = MODEL_DIR / "resume-parser-f16.gguf"
MODEL_PARTS = [
   "resume-parser-f16.gguf.part-00",
   "resume-parser-f16.gguf.part-01"
]
DEVICE = "CPU"
AVAILABLE_CPUS = os.cpu_count() or 1
CPU_THREADS = min(AVAILABLE_CPUS, 4)
MAX_TOKENS = 128
BENCHMARK_RUNS = 3

# --------------------------------------------------
# Validate GGUF model
# --------------------------------------------------
def validate_model(path):
   if not path.is_file():
       return False
   # Basic size and header validation
   if path.stat().st_size < 2.8 * 1024**3:
       return False
   with path.open("rb") as f:
       return f.read(4) == b"GGUF"

# --------------------------------------------------
# Download and merge model from GitHub
# --------------------------------------------------
def ensure_model():
   MODEL_DIR.mkdir(
       parents=True,
       exist_ok=True
   )
   if validate_model(MODEL_PATH):
       print("Using existing GGUF model")
       return MODEL_PATH
   print("Downloading model from GitHub...")
   temp_path = MODEL_PATH.with_suffix(".gguf.tmp")
   start = time.perf_counter()
   try:
       with temp_path.open("wb") as output:
           for part in MODEL_PARTS:
               url = f"{BASE_URL}/{part}"
               print(f"\nDownloading: {part}")
               downloaded = 0
               with requests.get(
                   url,
                   stream=True,
                   timeout=(30, 120)
               ) as response:
                   response.raise_for_status()
                   total_size = int(
                       response.headers.get(
                           "content-length", 0
                       )
                   )
                   for chunk in response.iter_content(
                       chunk_size=8 * 1024 * 1024
                   ):
                       if not chunk:
                           continue
                       output.write(chunk)
                       downloaded += len(chunk)
                       downloaded_mb = (
                           downloaded / 1024**2
                       )
                       if total_size:
                           progress = (
                               downloaded
                               / total_size * 100
                           )
                           print(
                               f"\r{downloaded_mb:.2f} MB "
                               f"({progress:.1f}%)",
                               end="",
                               flush=True
                           )
                       else:
                           print(
                               f"\r{downloaded_mb:.2f} MB",
                               end="",
                               flush=True
                           )
                   if total_size and downloaded != total_size:
                       raise IOError(
                           f"Incomplete download: {part}"
                       )
               print("\nPart downloaded successfully")
       if not validate_model(temp_path):
           raise ValueError(
               "Downloaded GGUF model is invalid"
           )
       temp_path.replace(MODEL_PATH)
   finally:
       temp_path.unlink(missing_ok=True)
   elapsed = time.perf_counter() - start
   print("\nModel downloaded successfully")
   print(f"Download time: {elapsed:.2f}s")
   return MODEL_PATH

# --------------------------------------------------
# Display system information
# --------------------------------------------------
def show_system_info():
   core = ov.Core()
   print("\n" + "=" * 60)
   print("SYSTEM INFORMATION")
   print("=" * 60)
   print("Operating system:", platform.system())
   print("Architecture:", platform.machine())
   print("Processor:", platform.processor())
   print("Python version:", platform.python_version())
   print("OpenVINO version:", ov.__version__)
   print("Available CPUs:", AVAILABLE_CPUS)
   print("Inference threads:", CPU_THREADS)
   print("Available devices:", core.available_devices)
   for device in core.available_devices:
       try:
           device_name = core.get_property(
               device,
               "FULL_DEVICE_NAME"
           )
           print(f"{device}: {device_name}")
       except Exception:
           pass

# --------------------------------------------------
# Load OpenVINO model
# --------------------------------------------------
def load_model():
   model_path = ensure_model()
   print("\n" + "=" * 60)
   print("MODEL INFORMATION")
   print("=" * 60)
   print("Model:", model_path)
   print(
       f"Model size: "
       f"{model_path.stat().st_size / 1024**2:.2f} MB"
   )
   print("Device:", DEVICE)
   print("Inference engine: OpenVINO GenAI")
   print("\nInitializing model...")
   start = time.perf_counter()
   properties = {}
   if DEVICE == "CPU":
       properties["INFERENCE_NUM_THREADS"] = (
           CPU_THREADS
       )
   try:
       # Default GGUF reader
       pipe = genai.LLMPipeline(
           str(model_path),
           DEVICE,
           **properties
       )
   except Exception as error:
       print("\nDefault GGUF reader failed:")
       print(error)
       print("\nTrying experimental GGUF frontend...")
       pipe = genai.LLMPipeline(
           str(model_path),
           DEVICE,
           GGUF_READER="FRONTEND",
           **properties
       )
   elapsed = time.perf_counter() - start
   print("\nModel initialized successfully")
   print(f"Model loading time: {elapsed:.2f}s")
   return pipe

# --------------------------------------------------
# Generation configuration
# --------------------------------------------------
def get_config():
   config = genai.GenerationConfig()
   config.max_new_tokens = MAX_TOKENS
   config.do_sample = False
   return config

# --------------------------------------------------
# Streaming response
# --------------------------------------------------
def streamer(text):
   print(
       text,
       end="",
       flush=True
   )
   return False

# --------------------------------------------------
# Resume prompt
# --------------------------------------------------
SYSTEM_PROMPT = """
You are a professional resume assistant.
Answer questions using only the provided resume.
Do not fabricate information.
Keep responses concise and professional.
""".strip()

RESUME_CONTEXT = """
The candidate is a Data Engineer with experience
in Microsoft Fabric, PySpark, Python, SQL,
Azure Data Factory, Azure SQL, Databricks,
Lakehouse, Data Warehouse and Medallion Architecture.
""".strip()

def build_prompt(question):
   return f"""
{SYSTEM_PROMPT}
Resume Context:
{RESUME_CONTEXT}
Question:
{question}
""".strip()

# --------------------------------------------------
# Generate response and measure performance
# --------------------------------------------------
def generate_answer(pipe, question):
   config = get_config()
   prompt = build_prompt(question)
   print("\nQuestion:", question)
   print("\nAnswer:")
   start = time.perf_counter()
   # List input enables performance metrics
   result = pipe.generate(
       [prompt],
       config,
       streamer=streamer
   )
   elapsed = time.perf_counter() - start
   print("\n\n" + "-" * 60)
   print(f"Response time: {elapsed:.4f}s")
   metrics = getattr(
       result,
       "perf_metrics",
       None
   )
   if metrics is not None:
       print(
           "Input tokens:",
           metrics.get_num_input_tokens()
       )
       print(
           "Generated tokens:",
           metrics.get_num_generated_tokens()
       )
       print(
           f"Time to first token: "
           f"{metrics.get_ttft().mean:.2f} ms"
       )
       print(
           f"Generation speed: "
           f"{metrics.get_throughput().mean:.2f} tokens/s"
       )
       print(
           f"Time per output token: "
           f"{metrics.get_tpot().mean:.2f} ms"
       )
   print("-" * 60)
   return elapsed

# --------------------------------------------------
# Benchmark
# --------------------------------------------------
def benchmark(pipe):
   question = "What are the technical skills?"
   timings = []
   print("\n" + "=" * 60)
   print("PERFORMANCE BENCHMARK")
   print("=" * 60)
   for run in range(BENCHMARK_RUNS):
       print(
           f"\nBenchmark run: "
           f"{run + 1}/{BENCHMARK_RUNS}"
       )
       elapsed = generate_answer(
           pipe,
           question
       )
       timings.append(elapsed)
   print("\n" + "=" * 60)
   print("BENCHMARK SUMMARY")
   print("=" * 60)
   print(f"First response: {timings[0]:.4f}s")
   print(f"Fastest response: {min(timings):.4f}s")
   print(f"Slowest response: {max(timings):.4f}s")
   print(
       f"Average response: "
       f"{statistics.mean(timings):.4f}s"
   )
   if len(timings) > 1:
       print(
           f"Warm response average: "
           f"{statistics.mean(timings[1:]):.4f}s"
       )

# --------------------------------------------------
# Interactive chatbot
# --------------------------------------------------
def chatbot(pipe):
   print("\n" + "=" * 60)
   print("OPENVINO RESUME ASSISTANT")
   print("Type 'exit' to stop")
   print("=" * 60)
   while True:
       question = input("\nYou: ").strip()
       if question.lower() in [
           "exit", "quit"
       ]:
           break
       if not question:
           continue
       try:
           generate_answer(
               pipe,
               question
           )
       except Exception as error:
           print("Inference error:", error)

# --------------------------------------------------
# Main
# --------------------------------------------------
def main():
   show_system_info()
   pipe = load_model()
   benchmark(pipe)
   chatbot(pipe)

if __name__ == "__main__":
   main()