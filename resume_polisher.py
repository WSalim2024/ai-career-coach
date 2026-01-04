import gradio as gr
from huggingface_hub import InferenceClient
import os

# CONFIGURATION
# ⚠️ Make sure to paste your actual HF Token here again if you copy-paste this file!
HF_TOKEN = os.getenv("HF_TOKEN")
MODEL_ID = "meta-llama/Meta-Llama-3-8B-Instruct"

client = InferenceClient(model=MODEL_ID, token=HF_TOKEN)


def polish_resume(position_name, resume_content, polish_instruction):
    system_message = "You are an expert career coach and resume writer."

    user_prompt = f"""
    Role: {position_name}
    Resume Content: {resume_content}
    Instruction: {polish_instruction}

    Task: Rewrite the resume content to better align with the Role. 
    If specific Instructions are provided, strictly follow them.
    Return only the polished resume content.
    """

    messages = [
        {"role": "system", "content": system_message},
        {"role": "user", "content": user_prompt}
    ]

    response = ""

    # --- ROBUST STREAMING LOOP ---
    try:
        for message in client.chat_completion(messages, max_tokens=1024, stream=True):
            # 1. Check if 'choices' list actually exists and has items
            if message.choices and len(message.choices) > 0:
                delta = message.choices[0].delta

                # 2. Check if 'content' exists in that choice
                if delta and delta.content:
                    token = delta.content
                    response += token
                    yield response
    except Exception as e:
        # If something weird happens, show the error in the box so you know
        yield f"Error during generation: {str(e)}"


# GRADIO INTERFACE
with gr.Blocks(title="Resume Polish Application") as app:
    gr.Markdown("## Resume Polish Application")
    gr.Markdown(
        "This application helps you polish your resume. Enter the position you want to apply for, your resume content, and specific instructions.")

    with gr.Row():
        with gr.Column():
            pos_input = gr.Textbox(label="Position Name", placeholder="Enter the name of the position...")
            content_input = gr.Textbox(label="Resume Content", placeholder="Paste your resume content here...",
                                       lines=15)
            instruction_input = gr.Textbox(label="Polish Instruction (Optional)",
                                           placeholder="Enter specific instructions or areas for improvement...",
                                           lines=2)
            submit_btn = gr.Button("Submit", variant="primary")
            clear_btn = gr.Button("Clear")

        with gr.Column():
            output = gr.Textbox(label="Polished Content", lines=20, interactive=False)

    # Button Logic
    submit_btn.click(
        fn=polish_resume,
        inputs=[pos_input, content_input, instruction_input],
        outputs=output
    )


    # Clear Logic
    def clear_inputs():
        return "", "", "", ""


    clear_btn.click(
        fn=clear_inputs,
        inputs=[],
        outputs=[pos_input, content_input, instruction_input, output]
    )

if __name__ == "__main__":
    app.launch()