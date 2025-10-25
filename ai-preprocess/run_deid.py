import os
import argparse
import logging
from tqdm import tqdm
import fitz  # PyMuPDF
import easyocr
import io
from PIL import Image

# Importiamo le nostre funzioni "aiutante"
from deid_text import anonymize_text
from deid_dicom import anonymize_dicom_file

# Configurazione del logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
log = logging.getLogger(__name__)

# --- INIZIALIZZAZIONE STRUMENTI (lenta, da fare una volta sola) ---
log.info("Inizializzazione lettore OCR (easyocr)... (può scaricare modelli la prima volta)")
# Inizializza il lettore OCR. Specifichiamo l'italiano e l'inglese.
try:
    ocr_reader = easyocr.Reader(['it', 'en'], gpu=True) 
    log.info("Lettore OCR inizializzato su GPU.")
except Exception as e:
    log.warning(f"Errore GPU per OCR ({e}), fallback su CPU.")
    ocr_reader = easyocr.Reader(['it', 'en'], gpu=False)
    log.info("Lettore OCR inizializzato su CPU.")

# Estensioni supportate
IMAGE_EXTENSIONS = ['.png', '.jpg', '.jpeg', '.bmp', '.heic']
PDF_EXTENSIONS = ['.pdf']
DICOM_EXTENSIONS = ['.dcm']
TEXT_EXTENSIONS = ['.txt']
# -----------------------------------------------------------------

def extract_text_from_image(file_bytes):
    """Estrae il testo da un'immagine usando easyocr."""
    results = ocr_reader.readtext(file_bytes)
    # Concatena tutti i pezzi di testo trovati
    return "\n".join([text for (bbox, text, prob) in results])

def extract_text_from_pdf(file_bytes):
    """Estrae il testo da un PDF usando pymupdf."""
    text = ""
    with fitz.open(stream=file_bytes, filetype="pdf") as doc:
        for page in doc:
            text += page.get_text()
    return text

def process_directory(input_dir, output_dir):
    """
    Analizza ricorsivamente la cartella di input, estrae il testo,
    lo anonimizza e lo salva come .txt nella cartella di output.
    """
    log.info(f"Avvio scansione cartella: {input_dir}")
    log.info(f"I risultati saranno salvati in: {output_dir}")
    
    for root, dirs, files in os.walk(input_dir):
        file_pbar = tqdm(files, desc=f"Processo {os.path.basename(root)}", leave=False)
        
        for filename in file_pbar:
            input_path = os.path.join(root, filename)
            
            # Calcola il percorso relativo per mantenere la struttura
            relative_path = os.path.relpath(input_path, input_dir)
            
            # Crea il percorso di output. 
            # NOTA: Convertiamo TUTTO in .txt, perché ci interessa solo il testo.
            # Esempio: /in/foto.jpg -> /out/foto.jpg.txt
            output_path = os.path.join(output_dir, f"{relative_path}.txt")
            
            os.makedirs(os.path.dirname(output_path), exist_ok=True)
            
            _, file_ext = os.path.splitext(filename)
            file_ext = file_ext.lower()
            
            extracted_text = ""
            try:
                # Leggi il file come bytes
                with open(input_path, 'rb') as f:
                    file_bytes = f.read()

                if file_ext in IMAGE_EXTENSIONS:
                    extracted_text = extract_text_from_image(file_bytes)
                
                elif file_ext in PDF_EXTENSIONS:
                    extracted_text = extract_text_from_pdf(file_bytes)
                
                elif file_ext in TEXT_EXTENSIONS:
                    # I file .txt sono già testo
                    extracted_text = file_bytes.decode('utf-8')
                
                elif file_ext in DICOM_EXTENSIONS:
                    # Il DICOM è un caso speciale: anonimizza il file originale
                    # e magari estrae anche i metadati testuali
                    output_dicom_path = os.path.join(output_dir, relative_path)
                    success = anonymize_dicom_file(input_path, output_dicom_path)
                    
                    # (Opzionale: estrarre testo anche da DICOM, se serve)
                    # dcm = pydicom.dcmread(input_path)
                    # extracted_text = dcm.StudyDescription ...
                    if not success:
                        log.warning(f"File DICOM saltato (errore anonimizzazione): {input_path}")
                    continue # Passa al prossimo file

                else:
                    log.warning(f"File saltato (tipo non supportato): {input_path}")
                    continue # Passa al prossimo file
                
                # --- FASE DI ANONIMIZZAZIONE ---
                # Qualsiasi testo estratto (da JPG, PDF, TXT) 
                # viene passato allo stesso anonimizzatore
                if extracted_text:
                    cleaned_text = anonymize_text(extracted_text)
                    
                    # Salva il testo pulito
                    with open(output_path, 'w', encoding='utf-8') as f_out:
                        f_out.write(cleaned_text)
                else:
                    log.info(f"Nessun testo estratto da: {input_path}")

            except Exception as e:
                log.error(f"Errore grave nel processare il file {input_path}: {e}")

    log.info("Processo di estrazione e anonimizzazione completato.")

def main():
    parser = argparse.ArgumentParser(
        description="Script per estrarre testo, anonimizzare (Testo, PDF, Immagini) e pulire (DICOM)."
    )
    parser.add_argument('--in', dest='input_dir', required=True, help="Cartella di input.")
    parser.add_argument('--out', dest='output_dir', required=True, help="Cartella di output (staging).")
    args = parser.parse_args()
    process_directory(args.input_dir, args.output_dir)

if __name__ == "__main__":
    main()