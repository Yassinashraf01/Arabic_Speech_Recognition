"""Upload the fine-tuned weights to the Hugging Face Hub (run once, from the repo root).

    python upload_to_hub.py YOUR-HF-USERNAME/whisper-small-casablanca

Needs a Hugging Face account and a token with WRITE permission
(huggingface.co/settings/tokens). You will be asked to paste the token.
"""
import sys

from huggingface_hub import HfApi, login

if len(sys.argv) != 2 or "/" not in sys.argv[1]:
    raise SystemExit("usage: python upload_to_hub.py YOUR-HF-USERNAME/whisper-small-casablanca")
repo_id = sys.argv[1]
login()                                            # asks for the token
api = HfApi()
api.create_repo(repo_id, repo_type="model", exist_ok=True)
api.upload_folder(folder_path="model", repo_id=repo_id, repo_type="model",
                  allow_patterns=["model.safetensors", "config.json", "generation_config.json"])
print("Done: https://huggingface.co/" + repo_id)
