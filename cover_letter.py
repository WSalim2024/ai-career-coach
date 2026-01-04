import gradio as gr
import os
from huggingface_hub import InferenceClient

# CONFIGURATION
# ⚠️ PASTE YOUR HUGGING FACE TOKEN HERE
HF_TOKEN = os.getenv("HF_TOKEN")
MODEL_ID = "meta-llama/Meta-Llama-3-8B-Instruct"

client = InferenceClient(model=MODEL_ID, token=HF_TOKEN)


def generate_cover_letter(company_name, position_name, job_description, resume_content):
    system_message = "You are a professional career coach. Write a compelling cover letter."

    user_prompt = f"""
    Write a cover letter for:
    Company: {company_name}
    Position: {position_name}

    Job Description:
    {job_description}

    My Resume:
    {resume_content}

    Task: meaningful connection between my resume skills and the job description. 
    Keep it professional, concise, and persuasive.
    """

    messages = [
        {"role": "system", "content": system_message},
        {"role": "user", "content": user_prompt}
    ]

    response = ""

    # --- ROBUST STREAMING LOOP ---
    try:
        for message in client.chat_completion(messages, max_tokens=1024, stream=True):
            if message.choices and len(message.choices) > 0:
                delta = message.choices[0].delta
                if delta and delta.content:
                    response += delta.content
                    yield response
    except Exception as e:
        yield f"Error during generation: {str(e)}"


# GRADIO INTERFACE
with gr.Blocks(title="Customized Cover Letter Generator") as app:
    gr.Markdown("## Customized Cover Letter Generator")

    with gr.Row():
        with gr.Column():
            company_input = gr.Textbox(label="Company Name", placeholder="Enter company name...")
            pos_input = gr.Textbox(label="Position Name", placeholder="Enter position name...")
            jd_input = gr.Textbox(label="Job Description", placeholder="Paste the job description...", lines=8)
            resume_input = gr.Textbox(label="Resume Content", placeholder="Paste your resume...", lines=8)
            submit_btn = gr.Button("Generate Cover Letter", variant="primary")

        with gr.Column():
            output = gr.Textbox(label="Customized Cover Letter", lines=25, interactive=False)

    submit_btn.click(
        fn=generate_cover_letter,
        inputs=[company_input, pos_input, jd_input, resume_input],
        outputs=output
    )

if __name__ == "__main__":
    app.launch()