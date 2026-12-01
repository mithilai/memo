"""Download the public pinned model into the workspace cache at setup time."""

from huggingface_hub import snapshot_download

from .io import ROOT, load_config


def main():
    config = load_config("study")
    location = snapshot_download(config["memory_model"], revision=config["memory_revision"], token=False,
                                 cache_dir=ROOT / ".cache" / "hf" / "hub",
                                 allow_patterns=["*.json", "*.safetensors", "merges.txt", "LICENSE"])
    print(location, flush=True)


if __name__ == "__main__":
    main()
