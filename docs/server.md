# Training server

Recorded 16 Dec 2026.

- Host: university GPU server of the Quantitative Linguistics group (address in the git-ignored
  `server.env`), plain SSH, no scheduler.
- GPUs: 2× NVIDIA RTX 4090, 24 GB each. CPU 32 cores, RAM 94 GB.
- `/home` is shared and was 98 % full: the project uses about 25 GB (venv 9.8 GB, models,
  data); the user's pip cache (9 GB of installation files) was cleared with her consent;
  everything is installed with `--no-cache-dir`.
- Python 3.12.9 (Miniforge; the system Python has no `venv` module). torch 2.14.0+cu130,
  transformers 5.25.1, peft 0.22.0, trl 1.20.0, vllm 0.35.0. Hugging Face reachable.
- Jobs: `scripts/remote.sh run GPU NAME CMD` starts only if the GPU is free (< 1 GB used).
