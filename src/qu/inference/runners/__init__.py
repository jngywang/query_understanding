"""One module per inference engine (hf / vllm / openai), each exposing `build(cfg) -> ModelRunner`.
Picked by `models.<role>.backend`; entry point: qu.inference.model_runner.build_runner."""
