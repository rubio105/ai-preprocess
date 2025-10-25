import os
import argparse
import logging
import shutil
from tqdm import tqdm
import faiss
from sentence_transformers import SentenceTransformer
import numpy as np

# Configurazione del logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
log = logging.getLogger(__name__)

# --- CONFIGURAZIONE ---
# Specifica il modello di embedding. 'all-MiniLM-L6-v2' è un ottimo
# modello di partenza: è piccolo, veloce ed efficace.
MODELO_EMBEDDING = 'all-MiniLM-L6-v2'

# Nome del file per l'indice RAG salvato
INDICE_FAISS_NOME = "rag_index.faiss"
INDICE_METADATI_NOME = "rag_index.meta"

# ----------------------

def initialize_models():
    """Carica il modello di Sentence Transformer."""
    log.info(f"Caricamento del modello di embedding: {MODELO_EMBEDDING}...")
    try:
        model = SentenceTransformer(MODELO_EMBEDDING)
        log.info("Modello di embedding caricato.")
        return model
    except Exception as e:
        log.error(f"Errore fatale: impossibile caricare il modello di embedding. {e}")
        log.error("Assicurati che 'sentence-transformers' sia in requirements.txt")
        raise

def process_and_index_files(input_dir, output_dir, model):
    """
    Processa i file in input_dir, crea l'indice FAISS e sposta i file.
    """
    log.info(f"Avvio indicizzazione RAG da: {input_dir}")
    
    all_texts = []
    text_metadata = [] # Per salvare i nomi dei file originali

    # --- 1. Raccolta Dati (Validazione Semplice) ---
    log.info("Fase 1: Scansione file di testo anonimizzati...")
    for root, dirs, files in os.walk(input_dir):
        for filename in files:
            # Ci interessano solo i file .txt (che contengono il testo pulito)
            if filename.endswith('.txt'):
                file_path = os.path.join(root, filename)
                try:
                    with open(file_path, 'r', encoding='utf-8') as f:
                        content = f.read()
                    
                    if content.strip(): # Valida che il file non sia vuoto
                        all_texts.append(content)
                        text_metadata.append(file_path) # Salva il percorso come metadato
                    else:
                        log.warning(f"File saltato (vuoto): {file_path}")
                except Exception as e:
                    log.error(f"Errore leggendo {file_path}: {e}")
            
            # Sposta i file DICOM anonimizzati
            elif filename.endswith('.dcm'):
                src_path = os.path.join(root, filename)
                dest_path = os.path.join(output_dir, "dicom_archive", os.path.relpath(src_path, input_dir))
                os.makedirs(os.path.dirname(dest_path), exist_ok=True)
                shutil.move(src_path, dest_path)

    if not all_texts:
        log.warning("Nessun file di testo trovato da indicizzare. Il RAG non sarà aggiornato.")
        return

    # --- 2. Creazione Vettori (Embedding) ---
    log.info(f"Fase 2: Creazione embeddings per {len(all_texts)} documenti...")
    embeddings = model.encode(all_texts, show_progress_bar=True)
    
    # Assicurati che gli embeddings siano in float32 (richiesto da FAISS)
    embeddings = np.array(embeddings).astype('float32')
    dimensione_vettore = embeddings.shape[1]
    log.info(f"Dimensione Vettore: {dimensione_vettore}")

    # --- 3. Indicizzazione (Packing nel RAG) ---
    log.info("Fase 3: Creazione e salvataggio indice FAISS...")
    # Crea un indice FAISS "piatto" (semplice e veloce)
    index = faiss.IndexFlatL2(dimensione_vettore)
    
    # Aggiungi i vettori all'indice
    index.add(embeddings)
    
    # Percorsi di salvataggio
    index_path = os.path.join(output_dir, INDICE_FAISS_NOME)
    meta_path = os.path.join(output_dir, INDICE_METADATI_NOME)
    
    # Salva l'indice FAISS
    faiss.write_index(index, index_path)
    
    # Salva i metadati (i nomi dei file) in un file di testo.
    # L'agente AI userà questo file per sapere che il "vettore n.5"
    # corrisponde al file "referto_xyz.txt".
    with open(meta_path, 'w', encoding='utf-8') as f:
        for path in text_metadata:
            f.write(f"{path}\n")
            
    log.info(f"Indice RAG salvato in: {index_path}")
    log.info(f"Metadati RAG salvati in: {meta_path}")
    
    # --- 4. Pulizia Staging ---
    log.info("Fase 4: Spostamento file di testo processati...")
    for path in text_metadata:
        try:
            # Sposta i file .txt processati in un archivio
            dest_path = os.path.join(output_dir, "text_archive", os.path.relpath(path, input_dir))
            os.makedirs(os.path.dirname(dest_path), exist_ok=True)
            shutil.move(path, dest_path)
        except Exception as e:
            log.error(f"Impossibile spostare file processato {path}: {e}")

    log.info("Storicizzazione RAG completata.")

def main():
    parser = argparse.ArgumentParser(
        description="Script per validare, creare l'indice RAG (FAISS) e impacchettare l'output."
    )
    parser.add_argument('--in', dest='input_dir', required=True, help="Cartella di input (staging).")
    parser.add_argument('--out', dest='output_dir', required=True, help="Cartella di output finale.")
    args = parser.parse_args()
    
    model = initialize_models()
    process_and_index_files(args.input_dir, args.output_dir, model)

if __name__ == "__main__":
    main()