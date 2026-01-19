# Pythia Hidden State Analysis - Token's Vector Representation

This repository contains experiments and tools for analyzing how token representations evolve across transformer layers in **EleutherAI’s Pythia-160M model**.

The goal of this project is to explore the **internal behavior of a small language model (SLM)** by tracking hidden states and measuring how token vectors change from early to late layers.


## 🔍 Motivation

Understanding how token representations transform across layers helps us answer:

- How does the model build semantic meaning?
- Where does contextualization begin?
- How do final layers shift representations toward prediction?
- What role does attention and MLP play in refining token vectors?

This project aims to provide an **interpretability workflow** for studying LLM internals.



## 🧠 Key Concepts Explored

| Layer Region | Behavior |
|------------|---------|
| Early Layers | Static token embedding → contextualization begins |
| Middle Layers | Semantic refinement and stabilization |
| Final Layers | Prediction shaping toward the logits space |

We observe a **Representation Shock** at the first transformer layer, followed by semantic stabilization, and finally projection toward next-token prediction.


## 📂 Repository Structure
```
|---- token_level_inspection/
|    |---- analyze_token_vector.ipynb
|    |---- extract_hidden_states.ipynb
|    |---- load_model.py
|    |---- sanity_checks.ipynb
|
|---- requirements.txt
|
|---- .gitignore
|
|---- README.md
```

## 🧪 How to Use this Repository?
1. Run packages installation, `pip install -r requirements.txt`

2. Go to token_level_inspection directory in the terminal, `cd token_level_inspection`

3. Download the pythia model by running the `load_model.py`. Then you will have a new directory named `pythia_model_and_tokenizer`.

4. Run `extract_hidden_states.py`. After that, you will get `hidden_states_result` directory which contains `hidden_states.pt` and `token_ids.pt`

5. You can use these files for the analysis. For the further details, you can check how I used all of these files in `analyze_token_vector.ipynb` and `sanity_checks.ipynb`.
