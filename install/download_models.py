"""Download the models of the MiniMax H3 + pi-H3 NVFP4 workflow into a ComfyUI models folder.
A file that already exists with the expected size is kept.

    python download_models.py <models dir>
"""
import os
import sys
import time

from huggingface_hub import hf_hub_download

OURS = "Maximilian228/MiniMax-H3-pi-H3-NVFP4-GPTQ"
COMFY = "Comfy-Org/MiniMax-H3"
# (repo, path in the repo = path under models/, size in bytes)
FILES = [
    (OURS, "diffusion_models/minimax_h3_fl2va_pruned_pih3_4step_nvfp4_fc2int8_gptq_bf16cal.safetensors", 14302909922),
    (OURS, "loras/pi_h3_4step_dwd_head_gptq_int8.safetensors", 642352928),
    (OURS, "text_encoders/qwen3vl_32b_minimax_h3_nvfp4_gptq.safetensors", 16461056970),
    (COMFY, "vae/minimax_h3_video_vae_fp16.safetensors", 5207808496),
    (COMFY, "vae/minimax_h3_audio_vae_fp32.safetensors", 605254808),
]


def main():
    models = os.path.abspath(sys.argv[1])
    for repo, path, size in FILES:
        dst = os.path.join(models, *path.split("/"))
        if os.path.exists(dst) and (size is None or os.path.getsize(dst) == size):
            print("  present: %s (%.1f GB)" % (path, os.path.getsize(dst) / 1e9))
            continue
        for attempt in range(1, 6):
            try:
                print("  downloading %s from %s" % (path, repo), flush=True)
                got = hf_hub_download(repo_id=repo, filename=path, local_dir=models)
                break
            except Exception as e:                      # network drops on 15 GB files: retry, the download resumes
                if attempt == 5:
                    raise
                print("  retry %d after: %s" % (attempt, e), flush=True)
                time.sleep(10 * attempt)
        if size is not None and os.path.getsize(got) != size:
            sys.exit("size mismatch for %s: %d bytes, expected %d" % (path, os.path.getsize(got), size))
        print("  ok: %s (%.1f GB)" % (path, os.path.getsize(got) / 1e9), flush=True)


if __name__ == "__main__":
    main()
