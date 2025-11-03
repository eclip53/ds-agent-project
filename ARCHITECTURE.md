# AI Agent Architecture

This document outlines the architecture of the **Self-Correcting Data Science Agent**.

### 1. Components
* **Planner (Model):** A `microsoft/Phi-3-mini-4k-instruct` model, fine-tuned with LoRA. This model is responsible for reasoning, planning, and code generation.
* **Tool (Executor):** A custom `CodeSandbox` class. This tool safely executes Python code strings in a `subprocess`, capturing `stdout` and `stderr`.
* **Prompt:** A `SYSTEM_PROMPT` that strictly instructs the model on its role, its available tools (the `<execute_python>` format), and the rules for self-correction.

### 2. Interaction Flow (ReAct Loop)
The agent uses a **ReAct (Reason + Act)** loop:
1.  **Reason:** The user's query is added to the history. The Planner (LLM) analyzes the history and generates a plan, which is a block of Python code.
2.  **Act:** The agent's code parser extracts this code and passes it to the `CodeSandbox` tool for execution.
3.  **Observe (Self-Correction):** The sandbox returns its result (`stdout` or `stderr`). This result is added to the chat history as a "user" message.
    * **On Success:** The Planner sees the successful `stdout` and decides if the task is complete (and provides a final answer) or if more code is needed.
    * **On Failure:** The Planner sees the `stderr` (e.g., `KeyError`), understands its mistake, and re-runs the loop, generating *new* code to fix the error.

### 3. Reasons for Choices
* **Phi-3-mini:** Chosen for its strong reasoning and coding capabilities in a small (3.8B) package, making it feasible to fine-tune and run.
* **LoRA:** Used for fine-tuning as it's highly parameter-efficient. It allowed us to "specialize" the model on our task (code generation and error correction) without re-training the entire model.
* **`subprocess` Sandbox:** Chosen over `exec()` for security. It isolates the agent's code, preventing it from crashing the main Streamlit application.
