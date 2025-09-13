from PIL import Image
from transformers import CLIPProcessor, CLIPModel
import torch
import requests

# Load CLIP
model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
cos = torch.nn.CosineSimilarity(dim=1)

# Dynamic threshold multipliers
AI_CONFIDENCE_MULTIPLIER = 0.7      # 70% confidence for AI rejection
POLLUTION_CONFIDENCE_MULTIPLIER = 0.55  # 55% confidence for pollution
DESCRIPTION_CONFIDENCE_MULTIPLIER = 0.55  # 55% confidence for description match

def infer_image(image_path, user_description):
    image = Image.open(image_path).convert("RGB")
    
    # --- Get embeddings ---
    inputs_image = processor(images=image, return_tensors="pt")
    image_emb = model.get_image_features(**inputs_image)

    # --- AI vs Real ---
    ai_texts = ["This is an AI-generated image.", "This is a real photograph."]
    inputs_text = processor(text=ai_texts, return_tensors="pt", padding=True)
    text_emb = model.get_text_features(**inputs_text)
    sims = cos(image_emb, text_emb)
    ai_sim, real_sim = sims[0].item(), sims[1].item()

    ai_conf = ai_sim / (ai_sim + real_sim)  # confidence ratio
    if ai_conf > AI_CONFIDENCE_MULTIPLIER:
        return {"status": "rejected", "reason": "AI-generated image detected"}

    # --- Pollution vs Clean ---
    pollution_texts = ["This image shows air pollution.", "This image shows a clean environment."]
    inputs_text = processor(text=pollution_texts, return_tensors="pt", padding=True)
    text_emb = model.get_text_features(**inputs_text)
    sims = cos(image_emb, text_emb)
    pollution_sim, clean_sim = sims[0].item(), sims[1].item()
    pollution_conf = pollution_sim / (pollution_sim + clean_sim)

    if pollution_conf < POLLUTION_CONFIDENCE_MULTIPLIER:
        # Not pollution
        credits_awarded = 0
        match = None
        status = "accepted"
    else:
        # --- Description match ---
        desc_texts = [user_description, "An image showing air pollution."]
        inputs_text = processor(text=desc_texts, return_tensors="pt", padding=True)
        text_emb = model.get_text_features(**inputs_text)
        sims_desc = cos(image_emb, text_emb)
        desc_conf = sims_desc[0].item() / (sims_desc[0].item() + sims_desc[1].item())
        match = desc_conf >= DESCRIPTION_CONFIDENCE_MULTIPLIER
        credits_awarded = 100 if match else 0
        status = "processed"

    # --- Send JSON info to next portal ---
    info = {
        "image_path": image_path,
        "user_description": user_description,
        "ai_similarity": ai_sim,
        "real_similarity": real_sim,
        "ai_confidence_ratio": round(ai_conf, 2),
        "pollution_similarity": pollution_sim,
        "clean_similarity": clean_sim,
        "pollution_confidence_ratio": round(pollution_conf, 2),
        "description_match_confidence_ratio": round(desc_conf, 2) if pollution_conf >= POLLUTION_CONFIDENCE_MULTIPLIER else None,
        "description_match": match
    }
    send_to_portal(info)

    return {
        "status": status,
        "credits_awarded": credits_awarded,
        "description_match": match
    }

def send_to_portal(data):
    url = "https://next-portal.example/api"
    headers = {"Content-Type": "application/json"}
    try:
        response = requests.post(url, json=data, headers=headers)
        return response.status_code
    except:
        return None
