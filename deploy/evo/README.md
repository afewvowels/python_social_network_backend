# monolith (EVO-X3): the switchboard

monolith runs **one thing at a time**: one language model, or the image models. `switchboard.py`
decides which and swaps them.

| Job | Units | Address |
|---|---|---|
| `llm/qwen4` | `llama@qwen4` (Qwen4 35B-A3B) | port 8080 |
| `llm/styletune` | `llama@styletune` (Gryphe Qwen4 StyleTune, Q5_K_M) | port 8080 |
| `llm/inkling` | `llama@inkling` (Inkling 2 Mini, Q8_0) | port 8080 |
| `llm/gptoss` | `llama@gptoss` (gpt-oss-120b) | port 8080 |
| `images` | `comfyui` + `monolith-images` (FLUX.2 klein 4B, full precision; FLUX 3 Klein available with `--engine flux3-klein`) | ComfyUI 8188 (whole home network) |

Every model uses port 8080, so clients never change their address, only the model name.

- **Manual:** `swap llm inkling`, `swap llm` (last-used model), `swap images`, `swap auto`,
  `swap status`. A manual swap pauses the automatic rules for 2 h (`HOLD=4 swap llm gptoss`).
- **On demand:** `social/llm.py` with `SWITCHBOARD_URL` set asks for the model it's about to use
  (`POST /want/llm?model=...`). Names are matched against `llm.models` and `llm.aliases` in
  `switchboard.json`, so `qwen/qwen4-35b-a3b` (the OpenRouter name in world.yaml) loads `qwen4`.
  The call waits while the box swaps, then holds that model for 15 minutes, renewed as calls keep coming.
- **Automatic:** when nobody holds the LLM and 10+ photos are waiting, swap to images; when the
  queue is empty (or after 45 min), swap back to the last model. Off until you set
  `"auto": {"enabled": true}` in `switchboard.json`.
- If a swap fails (a unit won't start or never answers), it puts back whatever was running.

## Install (on monolith)

    cd ~/projects/python_social_network_backend && git pull
    python3 -m venv .venv && .venv/bin/pip install "psycopg[binary]"

    sudo cp deploy/evo/llama@.service deploy/evo/comfyui.service deploy/evo/monolith-images.service \
            deploy/evo/switchboard.service /etc/systemd/system/
    sudo mkdir -p /etc/llama && sudo cp deploy/evo/llama/*.env /etc/llama/
    sudo nano /etc/llama/qwen4.env      # your exact Qwen4 35B-A3B repo:quant

    sudo nano /etc/switchboard.env      # DATABASE_URL=postgresql://social:<password>@192.168.86.153:5432
    sudo chmod 600 /etc/switchboard.env

    sudo cp deploy/evo/swap /usr/local/bin/swap
    sudo systemctl daemon-reload
    sudo systemctl enable --now switchboard
    swap status

Stop any llama-server or ComfyUI you started by hand first, so the ports are free. The `llama@*`,
`comfyui` and `monolith-images` units are started and stopped only by the switchboard; don't
`enable` them. To add a model: a new `/etc/llama/<name>.env`, a line in `llm.models` (and any
aliases), then `sudo systemctl restart switchboard`.

## Clients

`LLM_BASE_URL=http://<monolith-ip>:8080/v1` and `SWITCHBOARD_URL=http://<monolith-ip>:8099`
(in `.env`, or the daily services on pi-scripts) once the daily loop runs on monolith.
