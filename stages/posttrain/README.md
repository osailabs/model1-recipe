# Stage 3: Post-training (`model1.posttrain`)

Owns supervised and offline preference alignment before/alongside online RL:
- Supervised Fine-Tuning (SFT) with assistant-only loss masking
- Canonical chat, reasoning (`<think>`), and tool-call formatting templates
- Preference optimization (DPO / IPO / SimPO) and teacher->student distillation
