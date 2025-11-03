# 🤖 Self-Correcting Data Agent

This is a data science agent that can answer questions, write Python code, and self-correct from its own errors, all within a Streamlit chat interface.

This project was built to fulfill the requirements of the DS Internship Assignment, demonstrating a ReAct architecture, fine-tuning (LoRA), and a user interface.

## 🖥️ Prerequisites

To run this project locally, you will need:
* An **NVIDIA GPU** with at least 8GB of VRAM (for 8-bit loading).
* **Python** 3.10+ and `pip`.
* **Git**.

## 🚀 How to Run Locally

### 1. Clone the Repository
```bash
git clone https://github.com/your-username/your-project-name.git
cd your-project-name
```

### 2. Create a Virtual Environment
```bash
# Create the environment
python -m venv venv
# Activate it (Mac/Linux)
source venv/bin/activate
# Or activate it (Windows)
.\venv\Scripts\activate
```

### 3. Install Requirements
```bash
pip install -r requirements.txt
```

### 4. Add Your Secret Key
This project requires a Hugging Face token to load the `Phi-3-mini` model.

1.  **Create a Hugging Face account** and [generate a "Read" token](https://huggingface.co/settings/tokens).
2.  **Create the secrets file:**
    ```bash
    mkdir .streamlit
    touch .streamlit/secrets.toml
    ```
3.  **Edit the `secrets.toml` file** and add your key, like this:
    ```toml
    HF_TOKEN = "hf_...YourSecretTokenGoesHere..."
    ```
This file is listed in `.gitignore`, so your key will never be uploaded.

### 5. Run the App!
```bash
streamlit run app.py
```
