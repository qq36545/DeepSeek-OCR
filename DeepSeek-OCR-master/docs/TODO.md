# Remediation Roadmap

## P0 – Critical
- [ ] Replace all `eval` usage on model output with structured parsing (e.g., JSON/Pydantic) and validate bounding-box payloads before consumption.
- [ ] Defer construction of `LLM`/`AsyncLLMEngine` objects to explicit factory functions so importing `run_dpsk_ocr_*` modules no longer allocates GPU memory or threads.

## P1 – High
- [ ] Refactor `config.py` into a pure configuration module and move tokenizer/model loading to lazy factories to eliminate import-time side effects.
- [ ] Consolidate shared post-processing helpers (`re_match`, `draw_bounding_boxes`, markdown cleanup) into a reused utility module and invoke it from all run scripts.
- [ ] Externalize and validate runtime tuning knobs (`MAX_CONCURRENCY`, `NUM_WORKERS`, `gpu_memory_utilization`, prompts) via CLI arguments or environment variables with sensible defaults.

## P2 – Medium
- [ ] Rework `DeepseekOCRProcessor.tokenize_with_images` to accept the prompt text as an argument (or structured request) instead of pulling from the global `PROMPT` constant.
- [ ] Add structured exception handling and logging around image loading, preprocessing, and post-processing to prevent silent failures.
- [ ] Pool or memoize `DeepseekOCRProcessor` instances in the threaded preprocessors to avoid repetitive setup work.

## P3 – Low
- [ ] Remove dead/commented code paths and obsolete TODOs in `config.py`, `deepseek_ocr.py`, and `process/image_process.py` to improve readability.
- [ ] Document dependency pinning and security expectations for `trust_remote_code=True` usage.
