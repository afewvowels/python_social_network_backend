"""Make the Wan 2.2 14B image-to-video workflow for monolith.

    ~/ComfyUI/.venv/bin/python make_wan_workflow.py

Saves "Monolith - Wan 2.2 I2V.json" to ~/ComfyUI/user/default/workflows/ and lists any model files
still missing. Writes nothing else, so the photo worker's models and workflows are left alone.
Kept apart from make_workflows.py because Wan is a pair of models (high noise, then low noise),
and that script makes one workflow per file.
"""
import argparse
import json
import os

from make_workflows import MODELS, OUT, Graph

NAME = "Monolith - Wan 2.2 I2V.json"
HIGH, LOW = (f"wan2.2_i2v_{x}_noise_14B_fp8_scaled.safetensors" for x in ("high", "low"))
LORA_HIGH, LORA_LOW = (f"wan2.2_i2v_lightx2v_4steps_lora_v1_{x}_noise.safetensors" for x in ("high", "low"))
CLIP = "umt5_xxl_fp8_e4m3fn_scaled.safetensors"
VAE = "wan_2.1_vae.safetensors"          # the 14B models use the 2.1 VAE; the 2.2 VAE is for the 5B
NEEDS = [("diffusion_models", HIGH), ("diffusion_models", LOW), ("loras", LORA_HIGH), ("loras", LORA_LOW),
         ("text_encoders", CLIP), ("vae", VAE)]

PROMPT = ("She slowly shifts her weight and tilts her head, hair swaying, soft smile, "
          "light glinting off her skin, slow camera push-in")
STEPS, SPLIT, CFG, SHIFT, FPS = 4, 2, 1.0, 5.0, 16


def build(width, height, frames):
    g = Graph()
    M, C, L = [("model", "MODEL")], [("CONDITIONING", "CONDITIONING")], [("LATENT", "LATENT")]
    model_out = [("MODEL", "MODEL")]

    def branch(unet, lora, y):
        u = g.add("UNETLoader", [unet, "default"], outputs=model_out, pos=(40, y), size=(420, 90))
        r = g.add("LoraLoaderModelOnly", [lora, 1.0], M, model_out, (500, y), (420, 90))
        s = g.add("ModelSamplingSD3", [SHIFT], M, model_out, (960, y), (240, 60))
        g.link(u, 0, r, "model")
        g.link(r, 0, s, "model")
        return s

    high, low = branch(HIGH, LORA_HIGH, 40), branch(LOW, LORA_LOW, 180)
    clip = g.add("CLIPLoader", [CLIP, "wan", "default"], outputs=[("CLIP", "CLIP")], pos=(40, 330), size=(420, 110))
    vae = g.add("VAELoader", [VAE], outputs=[("VAE", "VAE")], pos=(40, 490), size=(420, 60))
    img = g.add("LoadImage", ["example.png", "image"], outputs=[("IMAGE", "IMAGE"), ("MASK", "MASK")],
                pos=(40, 600), size=(420, 420))
    pos = g.add("CLIPTextEncode", [PROMPT], [("clip", "CLIP")], C, (500, 330), (420, 180))
    # At CFG 1 the negative prompt has no effect, so it is just zeroed.
    neg = g.add("ConditioningZeroOut", [], [("conditioning", "CONDITIONING")], C, (500, 560), (240, 40))
    i2v = g.add("WanImageToVideo", [width, height, frames, 1],
                [("positive", "CONDITIONING"), ("negative", "CONDITIONING"), ("vae", "VAE"), ("start_image", "IMAGE")],
                [("positive", "CONDITIONING"), ("negative", "CONDITIONING"), ("latent", "LATENT")], (960, 330), (300, 220))
    ks_in = [("model", "MODEL"), ("positive", "CONDITIONING"), ("negative", "CONDITIONING"), ("latent_image", "LATENT")]
    k1 = g.add("KSamplerAdvanced", ["enable", 0, "randomize", STEPS, CFG, "euler", "simple", 0, SPLIT, "enable"],
               ks_in, L, (1300, 40), (320, 340))
    k2 = g.add("KSamplerAdvanced", ["disable", 0, "fixed", STEPS, CFG, "euler", "simple", SPLIT, 10000, "disable"],
               ks_in, L, (1300, 430), (320, 340))
    dec = g.add("VAEDecode", [], [("samples", "LATENT"), ("vae", "VAE")], [("IMAGE", "IMAGE")], (1660, 40), (200, 60))
    vid = g.add("CreateVideo", [FPS], [("images", "IMAGE")], [("VIDEO", "VIDEO")], (1660, 150), (240, 80))
    save = g.add("SaveVideo", ["video/monolith_wan", "auto", "auto"], [("video", "VIDEO")], pos=(1660, 280), size=(420, 640))

    g.link(clip, 0, pos, "clip")
    g.link(pos, 0, neg, "conditioning")
    g.link(pos, 0, i2v, "positive")
    g.link(neg, 0, i2v, "negative")
    g.link(vae, 0, i2v, "vae")
    g.link(img, 0, i2v, "start_image")
    for ks, model in ((k1, high), (k2, low)):
        g.link(model, 0, ks, "model")
        g.link(i2v, 0, ks, "positive")
        g.link(i2v, 1, ks, "negative")
    g.link(i2v, 2, k1, "latent_image")
    g.link(k1, 0, k2, "latent_image")
    g.link(k2, 0, dec, "samples")
    g.link(vae, 0, dec, "vae")
    g.link(dec, 0, vid, "images")
    g.link(vid, 0, save, "video")
    return g.json()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--width", type=int, default=480)
    ap.add_argument("--height", type=int, default=832)
    ap.add_argument("--frames", type=int, default=81, help="4n+1; 81 is about 5 s at 16 fps")
    a = ap.parse_args()
    if a.width % 16 or a.height % 16 or a.frames % 4 != 1:
        ap.error("width and height must be multiples of 16, and frames must be 4n+1")
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, NAME)
    with open(path, "w") as f:
        json.dump(build(a.width, a.height, a.frames), f, indent=1)
    print(f"saved {path}")
    missing = [f"{d}/{n}" for d, n in NEEDS if not os.path.exists(os.path.join(MODELS, d, n))]
    print("still needs:\n  " + "\n  ".join(missing) if missing else "all model files are in place")


if __name__ == "__main__":
    main()
