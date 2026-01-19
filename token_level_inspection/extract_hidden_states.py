import os
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer


# Load model and tokenizer
def process_hidden_states(input_text):
    # We already downloaded the model from load_model.py
    model_and_tokenizer_path="/Users/wahyu/Documents/Personal Projects/small-language-model-interpretation/pythia_model_and_tokenizer"
    model = AutoModelForCausalLM.from_pretrained(
        model_and_tokenizer_path,
        output_hidden_states=True
    )
    tokenizer = AutoTokenizer.from_pretrained(model_and_tokenizer_path)

    # Tokenize the input text
    inputs = tokenizer(input_text, return_tensors="pt")
    input_ids = inputs["input_ids"]

    # Forward propagation
    with torch.no_grad():
        output = model(**inputs)

    # Get hidden states vector
    hidden_state_vectors = output.hidden_states

    # Save hidden state vectors
    if not os.path.exists("./hidden_states_result"):
        os.mkdir("./hidden_states_result")

    torch.save(hidden_state_vectors, "./hidden_states_result/hidden_states.pt")
    torch.save(input_ids, "./hidden_states_result/token_ids.pt")


if __name__ == "__main__":
    process_hidden_states("who is the president of the united states?")