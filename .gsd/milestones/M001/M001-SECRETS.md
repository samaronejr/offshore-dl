# Secrets Manifest

**Milestone:** M001
**Generated:** 2026-03-15

### HF_TOKEN

**Service:** Hugging Face Hub
**Dashboard:** https://huggingface.co/settings/tokens
**Format hint:** `hf_xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx`
**Status:** pending
**Destination:** dotenv

1. Go to https://huggingface.co/settings/tokens
2. Click "New token" → name it `offshore-dl-thesis` → select "Read" access
3. Copy the generated token (starts with `hf_`)
4. This token is used for downloading foundation model weights (TimesFM 2.5, Chronos-2, PatchTST) — models are public but token avoids rate limits and is required on some HPC environments with restricted network access
