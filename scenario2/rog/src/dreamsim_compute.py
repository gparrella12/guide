from PIL import Image
import torch
import os
from dreamsim import dreamsim

def calculate_dreamsim_distance(img1, img2,model, preprocess, device):
    """
    Calcola la distanza DreamSim tra due immagini.

    :param image1_path: Percorso della prima immagine.
    :param image2_path: Percorso della seconda immagine.
    :param cache_dir: Percorso della directory cache per il modello DreamSim.
    :return: Valore della distanza DreamSim tra le due immagini.
    """
    # Carica e preprocessa le immagini
    img1 = preprocess(img1).to(device)
    img2 = preprocess(img2).to(device)

    # Calcola la distanza
    with torch.no_grad():
        distance = model(img1, img2).cpu().item()

    return distance