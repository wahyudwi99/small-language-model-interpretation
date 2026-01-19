import os
from transformers import AutoModelForCausalLM, AutoTokenizer


def load_pythia(model_repo,
                local_dir_path):
    # Create local dir
    if not os.path.exists(local_dir_path):
        os.mkdir(local_dir_path)

    # Download model with AutoModel and AutoTokenizer
    model = AutoModelForCausalLM.from_pretrained(model_repo)
    tokenizer = AutoTokenizer.from_pretrained(model_repo)

    # Save downloaded model to local dir path
    model.save_pretrained(local_dir_path)
    tokenizer.save_pretrained(local_dir_path)

if __name__ == "__main__":
    load_pythia(
        model_repo="EleutherAI/pythia-160m",
        local_dir_path="./pythia_model_and_tokenizer"
    )