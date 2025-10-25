import spacy
import scispacy
import logging

# Configura il logging per mostrare messaggi
logging.basicConfig(level=logging.INFO)
log = logging.getLogger(__name__)

# Tenta di caricare il modello scispacy.
# Questo è il motivo per cui dobbiamo installarlo separatamente.
try:
    nlp = spacy.load("en_core_sci_sm")
    log.info("Modello 'en_core_sci_sm' caricato con successo.")
except IOError:
    log.error("--- ERRORE MODELLO SPACY ---")
    log.error("Il modello 'en_core_sci_sm' non è installato.")
    log.error("Assicurati che lo script di avvio OVH esegua:")
    log.error("pip install https://s3-us-west-2.amazonaws.com/ai2-s2-scispacy/releases/v0.5.1/en_core_sci_sm-0.5.1.tar.gz")
    # In un ambiente reale, potresti voler sollevare un'eccezione
    nlp = None 
    raise

def anonymize_text(text_da_pulire: str) -> str:
    """
    Usa scispacy per trovare entità nel testo e sostituirle 
    con un placeholder generico (es. [DISEASE]).
    """
    
    if nlp is None:
        log.warning("NLP non inizializzato, restituisco il testo originale.")
        return text_da_pulire

    # Processa il testo con il modello NLP
    doc = nlp(text_da_pulire)
    testo_anonimizzato = text_da_pulire
    
    # Itera sulle entità trovate, partendo dalla fine
    # per evitare che gli indici si sballino durante la sostituzione.
    for ent in reversed(doc.ents):
        # Sostituisci l'entità con la sua etichetta
        placeholder = f"[{ent.label_}]" 
        
        testo_anonimizzato = (
            testo_anonimizzato[:ent.start_char] + 
            placeholder + 
            testo_anonimizzato[ent.end_char:]
        )
        
    return testo_anonimizzato

# --- Test di Esecuzione ---
if __name__ == "__main__":
    testo_referto_esempio = (
        "Patient John Doe, DOB 1980-01-15, was admitted to "
        "General Hospital with pneumonia. "
        "Prescription: 500mg of Amoxicillin."
    )
    
    testo_pulito = anonymize_text(testo_referto_esempio)
    
    print("--- TESTO ORIGINALE ---")
    print(testo_referto_esempio)
    print("\n--- TESTO ANONIMIZZATO PER RAG ---")
    print(testo_pulito)