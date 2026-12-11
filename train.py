from pypdf import PdfReader
from openai import OpenAI
from dotenv import load_dotenv
import numpy as np
import json
import faiss
import os

def file(text):
    reader=PdfReader(text)

    text=""

    for page in reader.pages:
        text +=(page.extract_text() or "")+"\n"
    
    
    return text
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
pdf_path = os.path.join(BASE_DIR, "SampleEmployeeHandbook.pdf")

text = file(pdf_path)

# text=file("SampleEmployeeHandbook.pdf")
print(len(text))

load_dotenv()
api_key=os.getenv("NVIDIA_API_KEY")
client=OpenAI(base_url="https://integrate.api.nvidia.com/v1",api_key=api_key)

chunk_size=500
over_lap=100

chunks=[]

start=0
while start<len(text):
    end=start+chunk_size
    chunks.append(text[start:end])
    start=end-over_lap
    
print(len(chunks))

response=client.embeddings.create(
    model="nvidia/nemotron-3.5-embed-1b",
    input=chunks,
    extra_body={"input_type":"passage"}
)

embeddings=[]
for item in response.data:
    embeddings.append(item.embedding)


vectors=np.array(embeddings,dtype="float32")


dimension=vectors.shape[1]

index=faiss.IndexFlatL2(dimension)
index.add(vectors)
print("ntotal:",index.ntotal)



with open(os.path.join(BASE_DIR, "chunks.json"), "w", encoding="utf-8") as f:
    json.dump(chunks,f)


print("saved:handbook.index and chunk.json")    