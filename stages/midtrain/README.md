# Stage 2: Midtraining (`model1.midtrain`)

Owns continual pretraining between base pretraining and post-training:
- Context-length extension (RoPE theta scaling / YaRN, context parallelism `cp > 1`)
- LR annealing phases over high-signal web, code, math, and synthetic reasoning corpora
- Checkpoint resumption from base pretrain (including cross-hardware TPU -> Blackwell transfers)
