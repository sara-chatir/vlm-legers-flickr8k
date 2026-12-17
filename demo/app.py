"""Démo : deux petits VLMs jugent si une phrase décrit bien une image.

Sur Kaggle (GPU T4, Internet activé) :
    pip install -q -U bitsandbytes accelerate num2words gradio
    python demo/app.py
"""
import os
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")  # un seul GPU

import gc
import glob
import time

import gradio as gr
import torch
from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig
from transformers.models.smolvlm import processing_smolvlm

# SmolVLM2 réclame num2words, qui sert seulement aux vidéos. Ici on n'utilise que des images.
if not processing_smolvlm.num2words:
    processing_smolvlm.num2words = str

MODELES = {
    "Qwen3-VL-2B": "Qwen/Qwen3-VL-2B-Instruct",
    "SmolVLM2-2.2B": "HuggingFaceTB/SmolVLM2-2.2B-Instruct",
}
VERSIONS = ["16 bits", "8 bits", "4 bits"]
etat = {"choix": None, "modele": None, "processor": None}

if torch.cuda.is_available():  # limite de 12 Go demandée par l'énoncé
    total = torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(min(1.0, 12 * 1024**3 / total), 0)


def charger(nom, version):
    """Charge le modèle demandé, seulement s'il n'est pas déjà en mémoire."""
    if etat["choix"] == (nom, version):
        return
    etat.update(choix=None, modele=None, processor=None)
    gc.collect()
    torch.cuda.empty_cache()

    options = {"dtype": torch.float16, "device_map": {"": 0}}
    if version == "8 bits":
        options["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
    elif version == "4 bits":
        options["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16)
    modele = AutoModelForImageTextToText.from_pretrained(MODELES[nom], **options)

    if nom.startswith("SmolVLM2"):  # corrige un bug de certaines versions de transformers
        id_image = modele.config.image_token_id

        def fusion(input_ids=None, inputs_embeds=None, image_hidden_states=None, **k):
            masque = (input_ids == id_image).unsqueeze(-1).to(inputs_embeds.device)
            images = image_hidden_states.reshape(-1, image_hidden_states.shape[-1])
            return inputs_embeds.masked_scatter(masque, images.to(inputs_embeds.device, inputs_embeds.dtype))

        modele.model.inputs_merger = fusion
    etat.update(choix=(nom, version), modele=modele, processor=AutoProcessor.from_pretrained(MODELES[nom]))


def preparer(image, question):
    messages = [{"role": "user", "content": [
        {"type": "image", "image": image.convert("RGB")}, {"type": "text", "text": question}]}]
    return etat["processor"].apply_chat_template(
        messages, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt",
    ).to("cuda", dtype=torch.float16)


def ids_du_mot(mot):
    ids = set()
    for v in [mot, " " + mot, mot.lower(), " " + mot.lower()]:
        t = etat["processor"].tokenizer.encode(v, add_special_tokens=False)
        if len(t) == 1:
            ids.add(t[0])
    return list(ids)


def calculer_note(image, phrase):
    """Note de 1 à 5, à partir de la confiance du modèle dans la réponse Yes."""
    entrees = preparer(image, "Does this caption correctly describe the image? "
                              f'Caption: "{phrase}" Answer only Yes or No.')
    with torch.no_grad():
        probas = torch.softmax(etat["modele"](**entrees).logits[0, -1].float(), dim=-1)
    oui, non = probas[ids_du_mot("Yes")].sum().item(), probas[ids_du_mot("No")].sum().item()
    return 1 + 4 * oui / (oui + non)


def infos(debut):
    memoire = torch.cuda.memory_allocated() / 1024**3
    return f"Modèle : {etat['choix'][0]}, {etat['choix'][1]}. Temps : {time.time() - debut:.2f} s. Mémoire du modèle : {memoire:.1f} Go."


def juger(image, phrase, nom, version):
    if image is None or not (phrase or "").strip():
        raise gr.Error("Ajoute une image et une phrase.")
    charger(nom, version)
    debut = time.time()
    note = calculer_note(image, phrase.strip())
    avis = "La phrase décrit bien l'image." if note > 3 else "La phrase ne correspond pas à l'image."
    return f"# {note:.1f} / 5\n{avis}", infos(debut)


def decrire(image, nom, version):
    if image is None:
        raise gr.Error("Ajoute une image.")
    charger(nom, version)
    debut = time.time()
    entrees = preparer(image, "Describe this image in one sentence.")
    with torch.no_grad():
        sortie = etat["modele"].generate(**entrees, do_sample=False, max_new_tokens=60)
    texte = etat["processor"].decode(sortie[0][entrees["input_ids"].shape[1]:], skip_special_tokens=True)
    return f"**Description :** {texte.strip()}", infos(debut)


with gr.Blocks(title="Un petit VLM comme juge") as app:
    gr.Markdown("# Un petit VLM comme juge\n"
                "Ajoute une image et une phrase en anglais. Le modèle dit si la phrase décrit bien l'image.")
    with gr.Row():
        with gr.Column():
            image = gr.Image(type="pil", label="Image", height=320)
            phrase = gr.Textbox(label="Phrase (en anglais)", placeholder="A man and a child are in a yellow kayak.")
        with gr.Column():
            nom = gr.Radio(list(MODELES), value="Qwen3-VL-2B", label="Modèle")
            version = gr.Radio(VERSIONS, value="16 bits", label="Précision")
            bouton_note = gr.Button("Juger la phrase", variant="primary")
            bouton_texte = gr.Button("Décrire l'image")
            resultat = gr.Markdown()
            details = gr.Markdown()

    # Exemples tirés de Flickr8k, si le jeu de données est ajouté au notebook
    kayak = glob.glob("/kaggle/input/**/1028205764_7e8df9a2ea.jpg", recursive=True)
    if kayak:
        gr.Examples([[kayak[0], "A man and a child are in a yellow kayak."],
                     [kayak[0], "A man and a child are in a red kayak."],
                     [kayak[0], "Two dogs are playing in the snow."]], [image, phrase])

    # Un seul calcul à la fois sur le GPU
    bouton_note.click(juger, [image, phrase, nom, version], [resultat, details], concurrency_id="gpu", concurrency_limit=1)
    bouton_texte.click(decrire, [image, nom, version], [resultat, details], concurrency_id="gpu")

if __name__ == "__main__":
    app.launch(share=True, show_error=True, allowed_paths=["/kaggle/input"])
