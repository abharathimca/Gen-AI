# Document ingestion
from pathlib import Path
from DocumentPreprocessor import DocumentPreprocessor
from Chunk_AI import smart_chunk

pdf_files = list((Path(__file__).resolve().parent / "Files").glob("*.pdf"))# every PDF in the data folder
def save_file(filename, text):     
    with open(filename, "w", encoding="utf-8") as file:
        file.write(text)

for filename in pdf_files:
    print(filename)
    if __name__ == "__main__":        
        processor = DocumentPreprocessor(header_margin=50, footer_margin=50)        
        clean_document = processor.extract_and_clean(filename)
        # save_file("2.pre-processing.txt",clean_document)
        print ("DOCUMENT PRE-PROCESSSING COMPLETED")
        chunks, method = smart_chunk(clean_document)        
        # save_file("2.Chunk.txt",chunks[0])
        print ("CHUNK COMPLETED")
        
    

