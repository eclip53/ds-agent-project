import streamlit as st
import torch
import gc
import subprocess
import sys
import re
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel
import os

# --- 1. App Configuration ---
st.set_page_config(
    page_title="Self-Correcting Data Agent",
    page_icon="🤖",
    layout="centered",
)

st.title("🤖 Self-Correcting Data Agent")
st.caption("An AI agent that answers questions about a CSV file by writing, executing, and self-correcting Python code.")

# --- 2. Model Loading (Cached) ---
@st.cache_resource
def load_models():
    model_id = "microsoft/Phi-3-mini-4k-instruct"
    adapter_path = "./phi3-lora-agent" 
    
    hf_token = st.secrets.get("HF_TOKEN")
    if not hf_token:
        st.error("HF_TOKEN not found in st.secrets. Please add it to your .streamlit/secrets.toml file.")
        return None, None

    # Load base model in 4-bit
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )
    
    base_model = AutoModelForCausalLM.from_pretrained(
        model_id,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=False, 
        token=hf_token,
    )

    tokenizer = AutoTokenizer.from_pretrained(model_id, token=hf_token)
    tokenizer.pad_token = tokenizer.eos_token
    
    print("✅ Base model and tokenizer loaded.")

    # Merge LoRA adapter
    try:
        model = PeftModel.from_pretrained(base_model, adapter_path)
        model = model.merge_and_unload()
        print("✅ LoRA adapter merged successfully!")
    except Exception as e:
        st.error(f"Failed to load LoRA adapter. Make sure the './phi3-lora-agent' folder is present. Error: {e}")
        return None, None

    return model, tokenizer

# --- 3. Agent Components ---
class CodeSandbox:
    def run(self, code_string: str):
        python_executable = sys.executable
        try:
            result = subprocess.run(
                [python_executable, "-c", code_string],
                capture_output=True, text=True, timeout=15,
            )
            if result.returncode == 0:
                return {"success": True, "stdout": result.stdout, "stderr": None}
            else:
                return {"success": False, "stdout": result.stdout, "stderr": result.stderr}
        except Exception as e:
            return {"success": False, "stdout": None, "stderr": f"Sandbox error: {str(e)}"}

csv_content = """id,name,department,salary,join_date,project_count
1,Alice,Engineering,120000,2021-05-15,5
2,Bob,Sales,85000,2022-01-10,2
3,Charlie,Engineering,135000,2020-03-22,8
4,David,Marketing,78000,2023-08-30,3
5,Eve,Sales,92000,2021-11-20,6
"""
with open("data.csv", "w") as f: f.write(csv_content)

SYSTEM_PROMPT = """
You are a Python data agent. Your task is to answer the user's query about 'data.csv'.
You MUST respond in one of two formats:
1.  **To run code:** Respond ONLY with a code block:
    <execute_python>
    # Your code here
    # Use print() for final answers
    # Use plt.savefig('plot.png') and plt.close() for plots
    </execute_python>
2.  **To give a final text answer:** Respond ONLY with plain text.
If you get an 'Execution Error', read the error and try again by generating a new <execute_python> block.
If the error is a KeyError (column not found), print the error and the available columns, then your task is complete.
If your code runs successfully and answers the question, your task is complete.
"""

code_context = "import pandas as pd\nimport matplotlib\nmatplotlib.use('Agg')\nimport matplotlib.pyplot as plt\ndf = pd.read_csv('data.csv')\n\n"

# --- 4. Main App Logic ---
try:
    model, tokenizer = load_models()
    sandbox = CodeSandbox()
    model_loaded = True
except Exception as e:
    st.error(f"Failed to load model. Please check your HF_TOKEN and file paths. Error: {e}")
    model_loaded = False

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        if message.get("type") == "code":
            st.code(message["content"], language="python")
        elif message.get("type") == "plot":
            st.image(message["content"])
        else:
            st.markdown(message["content"])

if prompt := st.chat_input("What's the average salary?"):
    if not model_loaded:
        st.error("Model is not loaded. Cannot process request.")
    else:
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        full_message_history = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Here is the dataset schema: \n{csv_content}\n\nMy question is: {prompt}"}
        ]

        with st.chat_message("assistant"):
            with st.spinner("🤖 Thinking..."):
                current_response = ""
                max_loops = 5
                
                for loop_count in range(max_loops):
                    prompt_string = tokenizer.apply_chat_template(full_message_history, tokenize=False, add_generation_prompt=True)
                    inputs = tokenizer(prompt_string, return_tensors="pt").to("cuda")
                    
                    outputs = model.generate(
                        **inputs, max_new_tokens=512, pad_token_id=tokenizer.eos_token_id,
                        eos_token_id=tokenizer.eos_token_id, do_sample=True, temperature=0.1, top_p=0.9
                    )
                    
                    input_token_length = inputs.input_ids.shape[1]
                    new_tokens = outputs[0][input_token_length:]
                    response_only = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
                    
                    full_message_history.append({"role": "assistant", "content": response_only})

                    code_match = re.search(r"(?:<execute_python>|)", response_only, re.DOTALL | re.IGNORECASE)
                    
                    if code_match:
                        code_to_run = code_match.group(1).strip()
                        st.markdown("🔧 I will run this code:")
                        st.code(code_to_run, language="python")
                        st.session_state.messages.append({"role": "assistant", "content": "🔧 I will run this code:"})
                        st.session_state.messages.append({"role": "assistant", "type": "code", "content": code_to_run})

                        full_code = code_context + code_to_run + "\nplt.close('all')"
                        result = sandbox.run(full_code)
                        
                        if result["success"]:
                            execution_feedback = f"Execution Output (stdout):\n{result['stdout']}"
                            st.markdown("✅ **Execution Success:**")
                            st.text(result['stdout'])
                            st.session_state.messages.append({"role": "user", "content": execution_feedback})
                            
                            if os.path.exists("plot.png"):
                                st.markdown("📊 Here is your plot:")
                                st.image("plot.png")
                                st.session_state.messages.append({"role": "assistant", "type": "plot", "content": "plot.png"})
                                os.remove("plot.png") # Clean up
                        
                        else:
                            execution_feedback = f"Execution Error (stderr):\n{result['stderr']}"
                            st.markdown("❌ **Execution Error:**")
                            st.text(result['stderr'])
                            st.session_state.messages.append({"role": "user", "content": execution_feedback})
                        
                        full_message_history.append({"role": "user", "content": execution_feedback})

                    else:
                        st.markdown(response_only)
                        st.session_state.messages.append({"role": "assistant", "content": response_only})
                        break
                
                if loop_count == max_loops - 1:
                    st.error("Agent stopped: Max loops reached.")
                    st.session_state.messages.append({"role": "assistant", "content": "Agent stopped: Max loops reached."})
