# monolith (EVO-X3): the switchboard

monolith's 128 GB can hold the LLMs **or** the big image models, not both. `switchboard.py` runs one
group of systemd units at a time and swaps them:

- **On demand:** anything using `social/llm.py` with `SWITCHBOARD_URL` set asks for the LLM first
  (`POST /want/llm`). If the box is on images, the call waits while it swaps back (a minute or two),
  then holds the LLM for 15 minutes, renewed as long as calls keep coming.
- **Automatic:** every 30 s, when nobody holds the LLM and 10+ photos are waiting, it swaps to images;
  when the queue is empty (or after 45 min) it swaps back. Off in `switchboard.json` until ComfyUI is
  set up on monolith (`"auto": {"enabled": true}`).
- **Manual:** `swap llm`, `swap images` (pauses the automatic rules for 2 h; `swap llm 4` for 4 h),
  `swap auto`, `swap status`.
- If a swap fails (a unit won't start or never answers), it puts the previous group back.

## Install (on monolith)

    cd ~/projects && git clone <backend repo> python_social_network_backend    # or git pull
    cd python_social_network_backend
    python3 -m venv .venv && .venv/bin/pip install "psycopg[binary]"

    # llama-server, one unit per model
    sudo cp deploy/evo/llama@.service deploy/evo/switchboard.service /etc/systemd/system/
    sudo mkdir -p /etc/llama && sudo cp deploy/evo/llama/*.env /etc/llama/
    sudo nano /etc/llama/qwen.env        # put in the Qwen you run by hand today (port 8080)

    # the switchboard reads the queue, so it needs the database (Keith types the password)
    echo 'DATABASE_URL=postgresql://social:<password>@192.168.86.153:5432' | sudo tee /etc/switchboard.env
    sudo chmod 600 /etc/switchboard.env

    sudo cp deploy/evo/swap /usr/local/bin/swap
    sudo systemctl daemon-reload
    sudo systemctl enable --now switchboard
    swap status

Stop the llama-servers you started by hand first, so the ports are free. Which models are in each
group, their health URLs and the timing rules are in `switchboard.json` (restart the switchboard
after editing it). The `llama@*` units are started and stopped only by the switchboard; don't
`enable` them.

## Clients

Set `SWITCHBOARD_URL=http://<monolith-ip>:8099` next to `LLM_BASE_URL` (in `.env`, or the
`kooknet-daily` / `braintrust-daily` services on pi-scripts) once the daily loop runs on monolith.

## Images group (not set up yet)

`comfyui.service` and `monolith-images.service` (the same `image_worker.py` as the tower, pointed at
monolith's ComfyUI) still need to be created; ComfyUI on Strix Halo needs a ROCm build of PyTorch.
Both workers share the same queue, so the tower keeps rendering whatever monolith doesn't.
