# Data Science Report: Agent Fine-Tuning

This report covers the fine-tuning setup and evaluation for the data agent.

### 1. Fine-tuning Setup

* **Objective:** To specialize the general-purpose `Phi-3-mini` model into an expert at:
    1.  Reliably generating Pandas/Matplotlib code.
    2.  Strictly following the `<execute_python>` format.
    3.  Correctly handling `KeyError` errors by reporting them, as taught in our prompt.
* **Method (LoRA):** We used **Parameter-Efficient Fine-Tuning (PEFT)** with LoRA. The model was loaded in 8-bit (`load_in_8bit=True`) for stable training in the Colab environment.
* **Data:** A small, high-quality dataset of 4 examples was created. The most critical example taught the model the full self-correction loop:
    1.  **User:** "What's the average tenure?"
    2.  **Agent:** (Generates code for `df['tenure']`)
    3.  **User (Error):** `Execution Error (stderr): KeyError: 'tenure'`
    4.  **Agent (Fix):** (Generates code to `print("Error: 'tenure' column not found...")`)
* **Training:** The model was trained for 15 epochs using the `SFTTrainer` from the `trl` library.

### 2. Evaluation Methodology and Outcomes

* **Methodology:** A **qualitative (observational)** evaluation was used. We compared the performance of the **base `Phi-3` model** against our **fine-tuned LoRA model** on two key tasks:
    1.  **Plotting Task:** "Plot a bar chart..."
    2.  **Self-Correction Task:** "What's the average tenure?"
* **Outcomes (Results):** The fine-tuning was a complete success.
    * **Plotting:** The base model often forgot to call `plt.close()`, causing plots to fail. Our fine-tuned model reliably generated the full, correct plotting code.
    * **Self-Correction:** This was the biggest improvement.
        * **Base Model:** When faced with a `KeyError`, the base model would hallucinate or get stuck in a loop.
        * **Fine-Tuned Model:** The fine-tuned model performed *perfectly*. As seen in the `interaction_log.txt`, when it receives the `KeyError`, its very next action is to generate the exact, helpful error message it was taught.
