import gradio as gr
from huggingface_hub import InferenceClient
import os

# CONFIGURATION
# ⚠️ PASTE YOUR HUGGING FACE TOKEN HERE
HF_TOKEN = os.getenv("HF_TOKEN")
MODEL_ID = "meta-llama/Meta-Llama-3-8B-Instruct"

client = InferenceClient(model=MODEL_ID, token=HF_TOKEN)


def career_advice(position_applied, job_description, resume_content):
    system_message = "You are a senior career advisor. Be critical, encouraging, and strategic."

    user_prompt = f"""
    Target Position: {position_applied}
    Job Description: {job_description}
    Candidate Resume: {resume_content}

    Task: Identify gaps in the resume compared to the job description. 
    Provide 3-5 specific, actionable bullet points on how to improve the resume or skills 
    to increase the chances of getting an interview.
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
with gr.Blocks(title="Career Advisor") as app:
    gr.Markdown("## Career Advisor")
    gr.Markdown("Get strategic advice on how to improve your chances for a specific role.")

    with gr.Row():
        with gr.Column():
            pos_input = gr.Textbox(label="Position Applied For", placeholder="Enter position...")
            jd_input = gr.Textbox(label="Job Description", placeholder="Paste JD here...", lines=10)
            resume_input = gr.Textbox(label="Your Resume Content", placeholder="Paste resume here...", lines=10)
            submit_btn = gr.Button("Get Advice", variant="primary")

        with gr.Column():
            output = gr.Textbox(label="Strategic Advice", lines=25, interactive=False)

    submit_btn.click(
        fn=career_advice,
        inputs=[pos_input, jd_input, resume_input],
        outputs=output
    )

if __name__ == "__main__":
    app.launch()