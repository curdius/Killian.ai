"""Index user-provided local coaching PDFs; no crawling or OCR. See README."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import re
import unicodedata
from collections import Counter
from killian.tools.literature_tool import ROOT, MODEL
from killian.tools.coaching_tool import COLLECTION

STOP = {'related articles','train your way','subscribe to our newsletter','train for your passion','guidance and education in...'}

def normalize(text):
    return ' '.join(unicodedata.normalize('NFKC',text).replace('\u00ad','').split())

def blocks_for(page):
    # PDF exports contain positioned blocks: do not flatten sidebars into prose.
    blocks=[]
    for b in page.get_text('dict',flags=0)['blocks']:
        lines=b.get('lines',[])
        spans=[s for l in lines for s in l['spans'] if s['text'].strip()]
        if not spans: continue
        text=normalize(' '.join(''.join(s['text'] for s in l['spans']) for l in lines))
        if not text: continue
        blocks.append({'text':text,'box':b['bbox'],'size':max(s['size'] for s in spans),'bold':all('bold' in s['font'].lower() or s['flags'] & 16 for s in spans)})
    return blocks

def extract(path):
    import fitz
    sections=[]; title=path.stem.split(' | ')[0]; published=''; section='Introduction'; stopped=False
    with fitz.open(path) as pdf:
        for page_no,page in enumerate(pdf,1):
            blocks=blocks_for(page)
            if not blocks: continue
            tall=page.rect.height > 2.4*page.rect.width
            # On tall browser exports the title is the prominent early block.
            # Use the TOC's position to exclude its entire right-hand column.
            candidates=[b for b in blocks if len(b['text'])>=15 and b['box'][1]<page.rect.height*.24 and b['box'][0]<page.rect.width*.65]
            heading=max(candidates,key=lambda b:b['size'],default=None) if page_no==1 else None
            if heading and heading['size']>=24:
                title=heading['text']
            toc=next((b for b in blocks if b['text'].lower().startswith('table of contents')),None)
            right=toc['box'][0]-2 if tall and toc else page.rect.width+1
            left=heading['box'][0]-25 if tall and heading else 0
            top=heading['box'][3] if tall and heading else 0
            body=[b for b in blocks if b['box'][0]>=left and b['box'][0]<right and b['box'][1]>=top]
            # Full-width text blocks can cross the TOC boundary slightly. Sort
            # only the surviving column by y coordinate, then x coordinate.
            body.sort(key=lambda b:(round(b['box'][1],1),b['box'][0]))
            sizes=Counter(round(b['size']) for b in body if len(b['text'])>100)
            normal=sizes.most_common(1)[0][0] if sizes else 12
            paragraphs=[]; skip_calculator=False
            def flush():
                if paragraphs:
                    sections.append((page_no,section,'\n'.join(paragraphs)))
                    paragraphs.clear()
            for b in body:
                text=b['text']; lower=text.lower().strip(' .')
                if lower in STOP: stopped=True; break
                if re.fullmatch(r'[A-Za-z]+ \d{1,2}, \d{4}',text): published=text; continue
                if lower.startswith(('by uphill athlete','table of contents','want to stop guessing?','hi, i’m maria','ask me anything')): continue
                if lower.startswith('one of the smartest things you can do') or lower.startswith('enter the numbers you know'):
                    skip_calculator=True; continue
                if skip_calculator:
                    if lower=='calculate training zones': skip_calculator=False
                    elif b['size']>=normal*1.25 and len(text)<140: skip_calculator=False
                    else: continue
                    if lower=='calculate training zones': continue
                if heading is b: continue
                if (b['size']>=normal*1.22 or (b['bold'] and len(text)<100)) and len(text)<160:
                    flush(); section=text; continue
                if lower.startswith(('for athletes who would rather not retest','subscribe to our newsletter')): continue
                if len(text)>12: paragraphs.append(text)
            flush()
            if stopped: break
    if sum(len(t) for _,_,t in sections)<300: raise ValueError('Not enough selectable article text; inspect PDF manually')
    return title,published,sections

def split(text,tokenizer):
    # Match MiniLM's 256-token maximum; leave space for special tokens.
    offsets=tokenizer(text,add_special_tokens=False,return_offsets_mapping=True,truncation=False,verbose=False)['offset_mapping']
    for start in range(0,len(offsets),175):
        part=offsets[start:start+220]
        if not part: break
        yield text[part[0][0]:part[-1][1]].strip()
        if start+220>=len(offsets): break

# The private PDF directory remains outside the package, at the project root.
def default_pdf_directory():
    root = Path(__file__).resolve().parents[1]
    preferred = root / '2Inject'
    legacy = root / '2inject'
    return preferred if preferred.exists() or not legacy.exists() else legacy


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('path',type=Path,nargs='?',default=default_pdf_directory(),help='One PDF or a folder of PDFs')
    parser.add_argument('--dry-run',action='store_true',help='Inspect extraction only; no embedding or database changes')
    parser.add_argument('--force',action='store_true',help='Re-embed unchanged PDFs as well')
    args=parser.parse_args(); path=args.path.expanduser()
    paths=[path] if path.is_file() and path.suffix.lower()=='.pdf' else sorted(p for p in path.rglob('*') if p.is_file() and p.suffix.lower()=='.pdf')
    if not paths: parser.error('No PDFs found')
    if not args.dry_run:
        import chromadb
        from chromadb.config import Settings
        from sentence_transformers import SentenceTransformer
        model=SentenceTransformer(MODEL,device='cpu',local_files_only=True,trust_remote_code=False)
        client=chromadb.PersistentClient(path=str(ROOT/'chroma'),settings=Settings(anonymized_telemetry=False))
        collection=client.get_or_create_collection(COLLECTION,embedding_function=None,metadata={'hnsw:space':'cosine'})
    ok=0; failures=[]
    for file in paths:
        try:
            title,published,sections=extract(file)
            print(f'{file.name}: {len(sections)} sections, {sum(len(t.split()) for _,_,t in sections)} words',flush=True)
            if args.dry_run:
                for p,s,t in sections: print(f'  p{p} | {s} | {len(t.split())} words')
            else:
                # Hash original PDF bytes for stable provenance and idempotent
                # re-runs. Identical copies are indexed only once.
                digest=hashlib.sha256(file.read_bytes()).hexdigest()
                sid='UA-'+digest[:12].upper()
                meta={'source_id':sid,'title':title,'publisher':'Uphill Athlete (user-supplied PDF collection)','filename':file.name,'date':published,'source':'coaching_pdf'}
                pairs=[(p,s,c) for p,s,t in sections for c in split(t,model.tokenizer)]
                ids=[hashlib.sha256(f'{sid}:{i}:{p}:{s}:{c}'.encode()).hexdigest() for i,(p,s,c) in enumerate(pairs)]
                if not ids:
                    raise ValueError('No non-empty chunks')
                existing=set(collection.get(where={'source_id':sid},include=[])['ids'])
                if not args.force and existing == set(ids):
                    print(f'  Already indexed {len(ids)} chunks | {sid}',flush=True)
                    ok+=1
                    continue
                for start in range(0,len(pairs),32):
                    batch=pairs[start:start+32]; texts=[t for _,_,t in batch]
                    vec=model.encode(texts,normalize_embeddings=True).tolist()
                    collection.upsert(ids=ids[start:start+32],documents=texts,embeddings=vec,metadatas=[meta|{'page':p,'section':s} for p,s,_ in batch])
                stale=existing-set(ids)
                if stale: collection.delete(ids=list(stale))
                print(f'  Indexed {len(pairs)} chunks | {sid}',flush=True)
            ok+=1
        except Exception as exc:
            failures.append({'file':file.name,'error':str(exc)}); print(f'  SKIPPED {file.name}: {exc}',flush=True)
    print(f'Processed {ok}/{len(paths)} PDFs; {len(failures)} failed.')
    if not args.dry_run:
        (ROOT/'coaching_ingestion_failures.json').write_text(json.dumps(failures,indent=2),encoding='utf-8')
        print(f'Coaching collection: {collection.count()} chunks | {ROOT / "chroma"}')
    if failures: raise SystemExit(1)

if __name__=='__main__': main()
