---
base_model: HuggingFaceTB/SmolVLM-500M-Instruct
library_name: peft
tags:
- lora
- chest-xray
---

# chestxray_smolvlm_lora (v1)

LoRA adapter (r=16, alpha=32, LLM projections only) for `HuggingFaceTB/SmolVLM-500M-Instruct`,
fine-tuned on Indiana University (OpenI) frontal chest X-ray reports. Used by ChestXStudio as the
default "v1" commentary model; see the repository README for usage.

Research and educational use only. Not a medical device.
