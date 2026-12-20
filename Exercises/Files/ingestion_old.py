# Document ingestion
from pathlib import Path
from DocumentPreprocessor import DocumentPreprocessor
from Chunk_AI import smart_chunk
from Embedding import embed_chunks, search
# from Vector import store_vectors, query_db
from Vector_faiss import FaissStore
import pytesseract
import sys

def save_file(filename, text):     
    with open(filename, "w", encoding="utf-8") as file:
        file.write(text)

def my_decorator(func):
    print(f"Decorating file: {func.__code__.co_filename}")
    print("--------------------------------")
    def wrapper(*args, **kwargs):
        print(f"{func.__name__} is started")
        result = func(*args, **kwargs)
        print(f"{func.__name__} is Ended")
        print(f"==============================")
        return result
    return wrapper

pdf_files = list((Path(__file__).resolve().parent / "Files").glob("*.*"))# every PDF in the data folder

for filename in pdf_files:    
    print (filename)
    if __name__ == "__main__": 
        extension = filename.suffix.lower()       
        print(extension)
        match extension:
            case ".txt" | ".md":
                from Py_txt_md_Preprocessing import read_text_file 
                clean_document = read_text_file(filename)
                # print(f"Details: Contains {len(clean_document.splitlines())} lines of text.")
                # if not clean_document:
                #     print("Empty file, skipping.")
                #     continue
                # if extension == ".md":
                #     chunks, method = chunk_markdown(clean_document, filename.name)
                # else:
                #     chunks, method = chunk_plain_text(clean_document, filename.name)
            case ".csv" | ".xlsx":
                print("Type: Spreadsheet / Tabular Data")
                print("Details: Structured row and column data.")
                break
            case ".jpg" | ".jpeg" | ".png":
                from Image_Preprocessing import preprocess, ocr 
                pytesseract.pytesseract.tesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'              
                clean = preprocess(filename, save_to="preprocessed.png")
                clean_document = ocr(clean)
                # print(f"{len(clean_document)} chars extracted; cleaned image saved to preprocessed.png")
                # print(clean_document[:300])                
            case ".py":
                from Py_txt_md_Preprocessing import read_python_file
                clean_document = read_python_file(filename)
            case ".pdf":
                processor = DocumentPreprocessor(header_margin=50, footer_margin=50)
                clean_document = processor.extract_and_clean(filename)
                # save_file("2.pre-processing.txt",clean_document)
                #print ("DOCUMENT PRE-PROCESSSING COMPLETED")                
            case _:  # Default case (acts like 'default' in other languages)
                print(f"Type: Unknown or unsupported format ({extension})")
                break        
       
        chunks, method = smart_chunk(clean_document)        
        # save_file("2.Chunk.txt",chunks[0])
        #print ("CHUNK COMPLETED")
           
        vectors = embed_chunks(chunks)
        # print(f"{len(chunks)} chunks -> embedding matrix {vectors.shape}")
        # for text, score in search("why split documents into pieces?", chunks, vectors):
        #     print(f"{score:.3f}  {text[:70]}...")
        #print("EMBEDDING ENDED")

        #chroma_db code
        # collection = store_vectors(chunks, vectors, source="intro.txt")
        # print(f"Stored {collection.count()} vectors")
        
        # for doc, score, meta in query_db(collection, "how do I search similar text fast?"):
        #     print(f"{score:.3f} [{meta['source']}#{meta['chunk_index']}] {doc[:70]}...")
       
        #FAISS
        db = FaissStore(dim=384)        
        print("count =", db.count())
        ids = db.add(vectors, chunks, metadata=[{"source": "doc.txt"}])   # Create
        # print("added", ids, "count =", db.count())
        db.save()
        print("added", ids, "count =", db.count())
        # print("vectors : ", db.get(db.count()), "chunk =", db.get(db.count())["text"])
        # print("after add  ->", FaissStore(dim=384).count(), "records")
        # print("get 2     ->", db.get(0)["text"])                              # Read
        # print("print(vectors[0]):", vectors[0])
        # print("search    ->", db.search(vectors[0], top_k=1)[0][2]["text"])   # Read
        # #db.update(2, text="chunk 2 (edited)", vector=rng.normal(size=384))    # Update
        # # print("updated   ->", db.get(2)["text"])
        # print("deleted   ->", db.delete([0, 4]), "count =", db.count())       # Delete
        
        # print("reopened  ->", FaissStore().count(), "records")


        """ delete the below once testing completed"""
        # save(index, chunks, source="faiss_chunks.txt")
        # print ("CHUNKS:", chunks)
        # print ("VECOTRS:",vectors)
        # save(index, vectors, source="faiss_vectors.txt")
        # print(f"Stored {index.ntotal} vectors (dim={index.d})")

        #index, meta = load()  # reload from disk to show persistence works
        # for doc, score, m in query_db(index, meta, "how do I search similar text fast?"):
        #     print(f"COMPLETED : {score:.3f} [{m['source']}#{m['chunk_index']}] {doc[:70]}...")
        

