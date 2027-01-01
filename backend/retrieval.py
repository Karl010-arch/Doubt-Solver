"""Private document retrieval with bounded extraction and explicit source labels."""
import base64
import binascii
import io
import math
import re
from collections import Counter
from .store import Problem

MAX_BYTES=5*1024*1024
MAX_TEXT=80000

def words(s):
    stop={"what","is","the","a","an","of","and","to","in","how","does","it","for","this","that","can","you","explain","please","with","are","about","me"}
    return [w for w in re.findall(r"[a-z0-9_]{2,}",s.casefold()) if w not in stop]

def extract(name,encoded):
    if not isinstance(encoded,str) or len(encoded)>MAX_BYTES*4//3+8:
        raise Problem(413,"Files must be at most 5 MB.")
    try: raw=base64.b64decode(encoded,validate=True)
    except (ValueError,binascii.Error): raise Problem(422,"Invalid file encoding.")
    if not raw or len(raw)>MAX_BYTES: raise Problem(413,"Files must be between 1 byte and 5 MB.")
    suffix=name.lower().rsplit(".",1)[-1]
    if suffix in ("txt","md","csv"):
        try: content=raw.decode("utf-8-sig")
        except UnicodeError: raise Problem(422,"Text files must use UTF-8.")
    elif suffix=="pdf":
        if not raw.startswith(b"%PDF"): raise Problem(422,"Invalid PDF.")
        try: from pypdf import PdfReader
        except ImportError: raise Problem(503,"Install requirements-media.txt to read PDFs.")
        try:
            reader=PdfReader(io.BytesIO(raw))
            if reader.is_encrypted: raise Problem(422,"Encrypted PDFs are not supported.")
            if len(reader.pages)>60: raise Problem(422,"Upload PDFs of 60 pages or fewer.")
            content="\n\n".join(f"Page {i+1}\n{page.extract_text() or ''}" for i,page in enumerate(reader.pages))
            if not re.sub(r"Page \d+","",content).strip(): content=""
        except Problem: raise
        except Exception: raise Problem(422,"This PDF could not be read.")
    elif suffix in ("png","jpg","jpeg","webp"):
        try:
            from PIL import Image
            import pytesseract
        except ImportError: raise Problem(503,"Install requirements-media.txt and Tesseract OCR to read screenshots.")
        try:
            image=Image.open(io.BytesIO(raw))
            if image.format not in ("PNG","JPEG","WEBP") or image.width*image.height>16000000: raise Problem(422,"Unsupported or oversized image.")
            content=pytesseract.image_to_string(image.convert("RGB"),timeout=30)
        except Problem: raise
        except Exception: raise Problem(422,"OCR failed. Install Tesseract and try a clear image.")
    else: raise Problem(422,"Use PDF, PNG, JPG, WEBP, TXT, MD or CSV.")
    content=content.replace("\x00","").strip()
    if not content: raise Problem(422,"No readable text was found. Scanned PDFs need OCR before uploading.")
    return content[:MAX_TEXT]

def chunks(s,size=850,overlap=150):
    for start in range(0,len(s),size-overlap):
        part=s[start:start+size].strip()
        if part: yield part
        if start+size>=len(s): break

def retrieve(question,docs,history="",limit=3):
    q=Counter(words(question))
    for w in words(history): q[w]+=0.25
    if not q:return []
    corpus=[]
    for doc in docs:
        for i,chunk in enumerate(chunks(doc["content"])):
            corpus.append((doc,i,chunk,Counter(words(chunk))))
    df=Counter()
    for _,_,_,terms in corpus: df.update(terms.keys())
    score=[]
    for doc,i,chunk,terms in corpus:
        value=sum(min(count,2)*(1+math.log((1+len(corpus))/(1+df[w])))*q[w] for w,count in terms.items() if w in q)/max(1,math.sqrt(sum(terms.values())))
        if value>0:score.append((value,doc,i,chunk))
    score.sort(key=lambda item:item[0],reverse=True)
    return [{"document_id":d["id"],"name":d["name"],"chunk":i+1,"excerpt":s} for _,d,i,s in score[:limit]]
