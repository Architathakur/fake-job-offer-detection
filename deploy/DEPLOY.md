# Deploying JobShield AI to Hugging Face Spaces

**Live (deployed 2026-07-25)**

- **App:** https://architath27-jobshield.static.hf.space
- **Space:** https://huggingface.co/spaces/Architath27/jobshield (free **static** Space)
- **Model:** https://huggingface.co/Architath27/jobshield-distilbert (ONNX int8 + fp32 + safetensors)

The live app lives in [`static-space/`](static-space/). The model runs **entirely in the
visitor's browser** via transformers.js (WebAssembly): the quantized ONNX (~65 MB) downloads
once from the model repo, is cached, then runs offline. This path is **free** — Hugging Face
now charges PRO for server-side Docker/Gradio Spaces, and only static Spaces are free.

## Update the live app

Edit `static-space/index.html`, then re-upload it to the Space:

```bash
python3 -c "from huggingface_hub import HfApi; HfApi().upload_file(path_or_fileobj='deploy/static-space/index.html', path_in_repo='index.html', repo_id='Architath27/jobshield', repo_type='space')"
```

The Space redeploys automatically. The `static-space/README.md` (Space card) can be re-uploaded the same way.

## Re-export the model (only if you retrain)

Export the fine-tuned model to ONNX (fp32 + int8 quantized) plus the fast `tokenizer.json`, then upload the folder:

```bash
python3 -c "from huggingface_hub import HfApi; HfApi().upload_folder(folder_path='<onnx_dir>', repo_id='Architath27/jobshield-distilbert', repo_type='model')"
```

The app loads `onnx/model_quantized.onnx` from that repo (see `MODEL_ID` in `static-space/index.html`).

## Preview locally

```bash
cd deploy/static-space
python -m http.server 8000   # then open http://localhost:8000
```

## Verified behaviour

- Real sample → **REAL**, scam sample → **FAKE** (~99.9% confidence), matching the training run.
- The model downloads from the Hub on first visit (~65 MB, cached thereafter); all inference is client-side, so nothing a visitor pastes is uploaded.
