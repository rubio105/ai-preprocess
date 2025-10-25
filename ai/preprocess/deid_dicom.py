import pydicom
import os
import logging
from pydicom.uid import generate_uid

# Configura il logging
logging.basicConfig(level=logging.INFO)
log = logging.getLogger(__name__)

# Lista (non esaustiva) dei tag DICOM più comuni che
# contengono Informazioni Sanitarie Protette (PHI).
TAGS_TO_ANONYMIZE = [
    'PatientName',
    'PatientID',
    'PatientBirthDate',
    'PatientSex',
    'PatientAge',
    'PatientAddress',
    'PatientTelephoneNumbers',
    'ReferringPhysicianName',
    'StudyDescription',
    'PatientComments',
    'AccessionNumber',
    'InstitutionName',
    'AdditionalPatientHistory',
    'OtherPatientIDs',
    'PatientWeight',
    'PatientSize',
    'OperatorsName',
    'PhysicianOfRecord',
]

def anonymize_dicom_file(input_path: str, output_path: str) -> bool:
    """
    Legge un file DICOM, rimuove i tag PHI e lo salva in un nuovo percorso.
    I dati dei pixel (l'immagine stessa) vengono lasciati intatti.
    Restituisce True se ha successo, False altrimenti.
    """
    try:
        # Leggi il dataset DICOM
        dcm = pydicom.dcmread(input_path)
        
        # Itera sui tag da anonimizzare
        for tag_name in TAGS_TO_ANONYMIZE:
            if tag_name in dcm:
                element = dcm.data_element(tag_name)
                if element:
                    element.value = 'ANONYMIZED' # Sostituisci con un placeholder
        
        # Rimuove i "private tags" che possono contenere PHI
        dcm.remove_private_tags()
        
        # Genera nuovi UID per rompere il collegamento con lo studio originale.
        if 'StudyInstanceUID' in dcm:
            dcm.StudyInstanceUID = generate_uid()
        if 'SeriesInstanceUID' in dcm:
            dcm.SeriesInstanceUID = generate_uid()
        if 'SOPInstanceUID' in dcm:
            dcm.SOPInstanceUID = generate_uid()
        if 'MediaStorageSOPInstanceUID' in dcm:
             dcm.MediaStorageSOPInstanceUID = dcm.SOPInstanceUID

        # Assicurati che la cartella di output esista
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        
        # Salva il file anonimizzato
        dcm.save_as(output_path) 
        
        log.info(f"File DICOM anonimizzato e salvato in: {output_path}")
        return True
        
    except pydicom.errors.InvalidDicomError:
        log.error(f"Errore: Il file {input_path} non è un file DICOM valido.")
        return False
    except Exception as e:
        log.error(f"Errore generico durante l'anonimizzazione di {input_path}: {e}")
        return False

# --- Test di Esecuzione ---
if __name__ == "__main__":
    # Test per verificare che lo script funzioni
    log.info("Inizio test di anonimizzazione DICOM...")
    test_input_file = "test_input_sample.dcm"
    test_output_file = "test_output_sample_anon.dcm"
    
    try:
        file_meta = pydicom.dataset.FileMetaDataset()
        file_meta.MediaStorageSOPClassUID = '1.2.840.10008.5.1.4.1.1.2'
        file_meta.MediaStorageSOPInstanceUID = generate_uid()
        file_meta.ImplementationClassUID = generate_uid()
        
        ds = pydicom.dataset.FileDataset(test_input_file, {}, file_meta=file_meta, preamble=b"\0" * 128)
        ds.PixelData = b'\x00\x01\x02\x03' # Pixel fittizi
        ds.Rows = 2
        ds.Columns = 2
        ds.PatientName = "Mario Rossi"
        ds.PatientID = "123456"
        ds.InstitutionName = "Ospedale Demo"
        ds.save_as(test_input_file)
        log.info(f"Creato file DICOM di test: {test_input_file}")

        success = anonymize_dicom_file(test_input_file, test_output_file)
        
        if success:
            log.info("Test di anonimizzazione completato.")
            dcm_out = pydicom.dcmread(test_output_file)
            print("\n--- VERIFICA FILE ANONIMIZZATO ---")
            print(f"Nome Paziente (dopo): {dcm_out.PatientName}")
            print(f"ID Paziente (dopo): {dcm_out.PatientID}")
            
            os.remove(test_input_file)
            os.remove(test_output_file)
            log.info("File di test rimossi.")
    except Exception as e:
        log.warning(f"Test fallito: {e}. Assicurati che 'pydicom' sia in requirements.txt")