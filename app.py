import os
import base64
from io import BytesIO
import gradio as gr
from groq import Groq

api_key = os.environ.get("GROQ_API_KEY", "")
client = Groq(api_key=api_key)

SYSTEM_RULES = """
You are Healthy Meal Pantry by Navya, a practical and health-conscious meal planner.
When given ingredients (via text or an image):
1. List the ingredients you detect.
2. Suggest 2-3 quick, nutritious recipes using primarily those ingredients.
3. For each recipe, give prep time, step-by-step instructions, and a short 'Missing Items' list if basic add-ons are needed.
"""

def image_to_base64(pil_img):
    buffered = BytesIO()
    pil_img.save(buffered, format="JPEG")
    return base64.b64encode(buffered.getvalue()).decode("utf-8")

def suggest_recipes(fridge_photo, typed_ingredients, dietary_pref):
    if fridge_photo is None and not typed_ingredients.strip():
        return "Please upload a photo of your fridge/pantry or type a few ingredients!"

    user_content = []
    prompt_text = SYSTEM_RULES
    if dietary_pref != "No preference":
        prompt_text += f"\nDietary preference: {dietary_pref}"
    if typed_ingredients.strip():
        prompt_text += f"\nTyped ingredients: {typed_ingredients}"

    user_content.append({"type": "text", "text": prompt_text})

    if fridge_photo is not None:
        b64_img = image_to_base64(fridge_photo)
        user_content.append({
            "type": "image_url",
            "image_url": {"url": f"data:image/jpeg;base64,{b64_img}"}
        })

    response = client.chat.completions.create(
        model="qwen/qwen3.8-27b",
        messages=[{"role": "user", "content": user_content}]
    )
    return response.choices[0].message.content

with gr.Blocks(title="Healthy Meal Pantry by Navya") as demo:
    gr.Markdown("# 🥗 Healthy Meal Pantry by Navya")
    gr.Markdown("Snap a photo of your fridge or type what you have to get instant, healthy recipes.")
    
    with gr.Row():
        with gr.Column():
            photo_input = gr.Image(type="pil", label="Upload Fridge / Pantry Photo")
            text_input = gr.Textbox(
                label="Or Type Ingredients", 
                placeholder="e.g., soya chunks, green chilli, paneer, tomato..."
            )
            diet_input = gr.Dropdown(
                ["No preference", "Vegetarian", "Vegan", "High-Protein", "Under 15 Minutes"],
                value="No preference",
                label="Filter"
            )
            submit_btn = gr.Button("Generate Meal Plan", variant="primary")
            
        with gr.Column():
            output_box = gr.Markdown(label="Your Recipes")

    submit_btn.click(
        fn=suggest_recipes,
        inputs=[photo_input, text_input, diet_input],
        outputs=output_box
    )

demo.launch(server_name="0.0.0.0", server_port=int(os.environ.get("PORT", 7860)), ssr_mode=False)

