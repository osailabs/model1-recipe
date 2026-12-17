# Infrastructure & Launchers (`infra/`)

Cluster orchestration, container definitions, and hardware environment scripts:
- `docker/` — Reproducible base images for NVIDIA Blackwell (CUDA/JAX/Torch), Google TPU VMs, and Tenstorrent Blackhole (`p150a`+)
- Slurm / Kubernetes / SkyPilot / TPU-VM launch scripts (keep secrets and cluster credentials out of Git)
