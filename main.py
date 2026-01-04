import gradio as gr
from huggingface_hub import InferenceClient
import os

# ==========================================
# CONFIGURATION
# ==========================================
# ⚠️ PASTE YOUR HUGGING FACE TOKEN HERE
HF_TOKEN = os.getenv("HF_TOKEN")
MODEL_ID = "meta-llama/Meta-Llama-3-8B-Instruct"

client = InferenceClient(model=MODEL_ID, token=HF_TOKEN)

# ==========================================
# CUSTOM CSS & THEME
# ==========================================

# 1. Cyber Theme Definition
cyber_theme = gr.themes.Soft(
    primary_hue="cyan",
    secondary_hue="slate",
    neutral_hue="slate",
).set(
    body_background_fill="#0f172a",
    block_background_fill="#1e293b",
    button_primary_background_fill="#06b6d4",
    button_primary_text_color="#ffffff",
    input_background_fill="#0f172a",
    input_border_color="#334155"
)

# 2. Custom CSS
custom_css = """
@import url('https://fonts.googleapis.com/css2?family=Orbitron:wght@400;700&display=swap');

/* Main Title Font */
h1 {
    font-family: 'Orbitron', sans-serif !important;
    color: #00e5ff !important;
    text-shadow: 0 0 10px #00e5ff;
    text-align: center;
}

/* Glowing Buttons */
.primary-btn {
    box-shadow: 0 0 15px rgba(6, 182, 212, 0.4) !important;
    transition: all 0.3s ease;
}
.primary-btn:hover {
    box-shadow: 0 0 25px rgba(6, 182, 212, 0.7) !important;
    transform: scale(1.02);
}

/* Terminal Input Style */
textarea, input {
    font-family: 'Consolas', 'Courier New', monospace !important;
    color: #e2e8f0 !important;
    border: 1px solid #334155 !important;
}

/* --- NEW: CENTERED SYSTEM TEXT --- */
.system-ready-container {
    display: flex;
    justify-content: center;     /* Horizontal Center */
    align-items: center;         /* Vertical Center */
    height: 300px;               /* Height buffer to push it to visually center */
    flex-direction: column;
}

.system-text {
    font-family: 'Consolas', 'Courier New', monospace;
    font-size: 3.5rem;           /* Big Text */
    font-weight: 700;
    color: #00FF41;              /* Terminal Green for contrast */
    text-transform: uppercase;
    letter-spacing: 4px;
    text-align: center;
    text-shadow: 0 0 15px rgba(0, 255, 65, 0.6);
}

.blinking-cursor {
    animation: blink 1s step-end infinite;
}

@keyframes blink {
    50% { opacity: 0; }
}
"""


# ==========================================
# LOGIC FUNCTIONS
# ==========================================

def get_stream(messages):
    """Helper to safely stream response from HF API"""
    response = ""
    try:
        for message in client.chat_completion(messages, max_tokens=1024, stream=True):
            if message.choices and len(message.choices) > 0:
                delta = message.choices[0].delta
                if delta and delta.content:
                    response += delta.content
                    yield response
    except Exception as e:
        yield f"Error during generation: {str(e)}"


def polish_resume_logic(pos, content, instruction):
    system_message = "You are an expert career coach. Polish the resume."
    user_prompt = f"Role: {pos}\nResume: {content}\nInstruction: {instruction}\nTask: Rewrite resume to align with role. Strictly follow instructions."
    messages = [{"role": "system", "content": system_message}, {"role": "user", "content": user_prompt}]
    yield from get_stream(messages)


def cover_letter_logic(company, pos, jd, resume):
    system_message = "You are an expert career coach. Write a cover letter."
    user_prompt = f"Company: {company}\nRole: {pos}\nJD: {jd}\nResume: {resume}\nTask: Write a professional cover letter connecting resume skills to the job description."
    messages = [{"role": "system", "content": system_message}, {"role": "user", "content": user_prompt}]
    yield from get_stream(messages)


def career_advice_logic(pos, jd, resume):
    system_message = "You are a strategic career advisor."
    user_prompt = f"Role: {pos}\nJD: {jd}\nResume: {resume}\nTask: Identify gaps and give 3-5 strategic tips to improve chances of getting an interview."
    messages = [{"role": "system", "content": system_message}, {"role": "user", "content": user_prompt}]
    yield from get_stream(messages)


# ==========================================
# UI NAVIGATION & LAYOUT
# ==========================================

with gr.Blocks(title="AI Career Coach") as app:
    # --- HEADER ---
    gr.HTML("<h1>🚀 AI COMMAND CENTER // CAREER COACH</h1>")

    # ==========================
    # 1. MAIN MENU PAGE
    # ==========================
    with gr.Column(visible=True) as main_menu:
        # --- NEW: Big Centered Text ---
        gr.HTML("""
            <div class="system-ready-container">
                <div class="system-text">
                    SYSTEM READY.<br>SELECT MODULE<span class="blinking-cursor">_</span>
                </div>
            </div>
        """)

        with gr.Row():
            btn_polisher = gr.Button("📄 RESUME POLISHER", variant="primary", size="lg", elem_classes="primary-btn")
            btn_cover = gr.Button("✉️ COVER LETTER GEN", variant="primary", size="lg", elem_classes="primary-btn")
            btn_advisor = gr.Button("💡 CAREER STRATEGIST", variant="primary", size="lg", elem_classes="primary-btn")

    # ==========================
    # 2. RESUME POLISHER PAGE
    # ==========================
    with gr.Column(visible=False) as page_polisher:
        gr.Markdown("## 📄 MODULE: RESUME POLISHER")
        with gr.Row():
            back_btn_1 = gr.Button("⬅️ RETURN TO BASE", variant="secondary")

        with gr.Row():
            with gr.Column():
                rp_pos = gr.Textbox(label="TARGET PROTOCOL (POSITION)")
                rp_content = gr.Textbox(label="SOURCE DATA (RESUME)", lines=10)
                rp_instr = gr.Textbox(label="OVERRIDE INSTRUCTIONS (OPTIONAL)")
                rp_submit = gr.Button(">> INITIALIZE POLISH", variant="primary", elem_classes="primary-btn")
            with gr.Column():
                rp_out = gr.Textbox(label="OPTIMIZED OUTPUT", lines=15, interactive=False)

        rp_submit.click(polish_resume_logic, [rp_pos, rp_content, rp_instr], rp_out)

    # ==========================
    # 3. COVER LETTER PAGE
    # ==========================
    with gr.Column(visible=False) as page_cover:
        gr.Markdown("## ✉️ MODULE: COVER LETTER GEN")
        with gr.Row():
            back_btn_2 = gr.Button("⬅️ RETURN TO BASE", variant="secondary")

        with gr.Row():
            with gr.Column():
                cl_comp = gr.Textbox(label="TARGET ENTITY (COMPANY)")
                cl_pos = gr.Textbox(label="TARGET ROLE")
                cl_jd = gr.Textbox(label="JOB PARAMETERS (JD)", lines=5)
                cl_resume = gr.Textbox(label="SOURCE DATA (RESUME)", lines=5)
                cl_submit = gr.Button(">> GENERATE TRANSMISSION", variant="primary", elem_classes="primary-btn")
            with gr.Column():
                cl_out = gr.Textbox(label="GENERATED TRANSMISSION", lines=15, interactive=False)

        cl_submit.click(cover_letter_logic, [cl_comp, cl_pos, cl_jd, cl_resume], cl_out)

    # ==========================
    # 4. CAREER ADVISOR PAGE
    # ==========================
    with gr.Column(visible=False) as page_advisor:
        gr.Markdown("## 💡 MODULE: CAREER STRATEGIST")
        with gr.Row():
            back_btn_3 = gr.Button("⬅️ RETURN TO BASE", variant="secondary")

        with gr.Row():
            with gr.Column():
                ca_pos = gr.Textbox(label="TARGET OBJECTIVE")
                ca_jd = gr.Textbox(label="MISSION PARAMETERS (JD)", lines=5)
                ca_resume = gr.Textbox(label="CURRENT STATUS (RESUME)", lines=5)
                ca_submit = gr.Button(">> ANALYZE GAPS", variant="primary", elem_classes="primary-btn")
            with gr.Column():
                ca_out = gr.Textbox(label="STRATEGIC ANALYSIS", lines=15, interactive=False)

        ca_submit.click(career_advice_logic, [ca_pos, ca_jd, ca_resume], ca_out)


    # ==========================
    # NAVIGATION EVENT HANDLERS
    # ==========================

    def navigate(target):
        return {
            main_menu: gr.update(visible=(target == "menu")),
            page_polisher: gr.update(visible=(target == "polisher")),
            page_cover: gr.update(visible=(target == "cover")),
            page_advisor: gr.update(visible=(target == "advisor"))
        }


    # Navigation Logic
    btn_polisher.click(lambda: navigate("polisher"), None, [main_menu, page_polisher, page_cover, page_advisor])
    btn_cover.click(lambda: navigate("cover"), None, [main_menu, page_polisher, page_cover, page_advisor])
    btn_advisor.click(lambda: navigate("advisor"), None, [main_menu, page_polisher, page_cover, page_advisor])

    back_btn_1.click(lambda: navigate("menu"), None, [main_menu, page_polisher, page_cover, page_advisor])
    back_btn_2.click(lambda: navigate("menu"), None, [main_menu, page_polisher, page_cover, page_advisor])
    back_btn_3.click(lambda: navigate("menu"), None, [main_menu, page_polisher, page_cover, page_advisor])

if __name__ == "__main__":
    app.launch(theme=cyber_theme, css=custom_css)