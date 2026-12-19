# Tower services (iBuyPower tower, RTX 4060)

- `comfyui.service` — ComfyUI on the 4060, port 8188, starts on boot, restarts on crash.
- `kooknet-images.service` — `image_worker.py`, renders pending post photos forever. Waits for
  ComfyUI before claiming any photos. Reads `DATABASE_URL` from `~/ComfyUI/worker.env`.

Logs: `journalctl -u comfyui -f` and `journalctl -u kooknet-images -f`.

## FLUX.2 [klein] 4B

Models (in `~/ComfyUI/models/`): `diffusion_models/flux-2-klein-4b-fp8.safetensors`,
`text_encoders/qwen_3_4b.safetensors`, `vae/flux2-vae.safetensors`. ComfyUI must be recent
(`git pull`) for the FLUX.2 nodes.

**Batching nodes.** The text encoder (~7.5 GB) and diffusion model (~4 GB) don't fit in the 4060's
8 GB together. `comfy_nodes/kooknet_conditioning` adds two tiny nodes so the workers encode a whole
batch of prompts first and then render the whole batch, swapping models twice per batch instead of
twice per photo. Install once:

    ln -s ~/python_social_network_backend/deploy/tower/comfy_nodes/kooknet_conditioning ~/ComfyUI/custom_nodes/
    sudo systemctl restart comfyui

(or copy the folder there). Without them the workers still run FLUX, one photo at a time.

    python image_worker.py --worlds kooknet --engine flux2-klein --backfill          # FLUX version of every photo
    python portrait_worker.py --world kooknet --all --seeds 2 --engine flux2-klein   # FLUX portrait candidates

`--batch 16` is the default; `--batch 1` turns batching off.
