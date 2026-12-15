"""Offline ingestion command (network only for public literature and model weights).
Run: python -m scripts.build_literature [--per-topic 8] or --doi DOI (repeatable).
Use --retry-failed to retry only previously failed DOI downloads.
Only open-access CC BY / CC0 full text with verified PMC and PubMed IDs is indexed.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import re
import time
import os
os.environ.setdefault('HF_HUB_DISABLE_TELEMETRY','1')
os.environ.setdefault('ANONYMIZED_TELEMETRY','False')
import xml.etree.ElementTree as ET
from urllib.parse import urlencode
from urllib.request import Request, urlopen
from killian.tools.literature_tool import ROOT, MODEL, COLLECTION, QUERIES
from killian.tools.pubmed_tool import TOPIC_TERMS

BASE='https://www.ebi.ac.uk/europepmc/webservices/rest/'
# Publisher-verified starter selection; supplementary topical discovery below is
# labelled separately, not attributed to a Research Topic without verification.
COLLECTIONS={
 'distribution':('Training intensity, volume and recovery distribution among elite and recreational endurance athletes','https://www.frontiersin.org/research-topics/4444/training-intensity-volume-and-recovery-distribution-among-elite-and-recreational-endurance-athletes'),
 'who_runs':('Who Runs? Recreational Endurance Athletes, Volume I','https://www.frontiersin.org/research-topics/9610/community-series-who-runs-psychological-physiological-and-pathophysiological-aspects-of-recreational-endurance-athletes---volume-i/magazine'),
}
SEEDS={
 '10.3389/fphys.2019.00592':'distribution', '10.3389/fphys.2016.00642':'distribution', '10.3389/fphys.2018.00845':'distribution',
 '10.3389/fpsyg.2020.02247':'who_runs','10.3389/fphys.2019.01189':'who_runs','10.3389/fspor.2019.00070':'who_runs',
 '10.3389/fpsyg.2020.00545':'who_runs','10.3389/fpsyg.2019.01278':'who_runs','10.3389/fpsyg.2019.02259':'who_runs',
 '10.3389/fpsyg.2019.02406':'who_runs','10.3389/fphys.2019.01349':'who_runs',
 '10.3389/fphys.2015.00295':'','10.3389/fspor.2023.1258585':'', '10.3389/fspor.2026.1858271':'',
}

# Download public literature with bounded retries; one failed article must not stop ingestion.
def fetch(path, **params):
    url=BASE+path+('?' + urlencode(params) if params else '')
    for attempt in range(3):
        try:
            time.sleep(.35)
            with urlopen(Request(url,headers={'User-Agent':'KillianPersonalLiterature/1.0'}),timeout=30) as response:
                data=response.read(12_000_001)
            if len(data)>12_000_000: raise ValueError('Response too large')
            return data
        except (OSError, TimeoutError):
            if attempt==2: raise
            time.sleep(2**attempt)

# Find Europe PMC metadata before downloading the full-text XML.
def search(query, limit):
    return json.loads(fetch('search',query=query,format='json',resultType='core',pageSize=limit))['resultList']['result']

def plain(node):
    if node is None: return ''
    return ' '.join(''.join(node.itertext()).split())

# Accept only the configured open licences; never ingest full text merely because it is reachable.
def license_url(root):
    for node in root.findall('.//article-meta/permissions/license'):
        vals=list(node.attrib.values())+[v for n in node.iter() for v in n.attrib.values()]
        vals.append(plain(node))
        for value in vals:
            m=re.search(r'https?://creativecommons\.org/(?:licenses/by/[0-9.]+|publicdomain/zero/[0-9.]+)(?:/|\b)',value,re.I)
            if m: return m.group(0)
        if re.search(r'\bCC BY\b(?![-\w])',plain(node),re.I) and not re.search(r'CC BY[- ](?:NC|ND|SA)',plain(node),re.I):
            return 'CC BY (as stated in article license)'
    return None

# Split each JATS section independently so the retriever can cite its location.
def chunks(root, tokenizer):
    # Token counts match the embedding encoder, rather than silently truncating
    # long paragraphs. The model accepts a maximum of 256 wordpiece tokens.
    def split(label, text):
        offsets=tokenizer(text,add_special_tokens=False,return_offsets_mapping=True,truncation=False,verbose=False)['offset_mapping']
        for start in range(0,len(offsets),175):
            block=offsets[start:start+220]
            if not block: break
            yield label, text[block[0][0]:block[-1][1]].strip()
            if start+220>=len(offsets): break
    abstract=root.find('./front/article-meta/abstract')
    if abstract is not None:
        yield from split('Abstract',plain(abstract))
    def walk(node, parent='Body'):
        title=plain(node.find('title'))
        label=(parent+' / '+title if title else parent)
        paras=[plain(p) for p in node.findall('p')]
        if paras: yield from split(label,'\n'.join(paras))
        for sec in node.findall('sec'): yield from walk(sec,label)
    body=root.find('body')
    if body is not None: yield from walk(body)

# The retry report contains public DOI identifiers only. It is independent of the
# Chroma index and is updated atomically, so a failed retry never wipes the index.
def read_failures(path):
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding='utf-8'))
    return {doi: entry for doi, entry in data.items() if isinstance(entry, dict)}


def save_failures(path, failures):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(failures, indent=2, sort_keys=True) + '\n', encoding='utf-8')
    temp.replace(path)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--per-topic',type=int,default=8,choices=range(0,31),metavar='0..30')
    group=parser.add_mutually_exclusive_group()
    group.add_argument('--doi', action='append', help='Index only this DOI; repeat for more articles')
    group.add_argument('--retry-failed', action='store_true', help='Retry only DOIs in the failure report')
    args=parser.parse_args()
    ROOT.mkdir(parents=True,exist_ok=True)
    report = ROOT/'failed_articles.json'
    failures = read_failures(report)
    targeted = args.doi is not None or args.retry_failed
    requested = list(dict.fromkeys(d.strip().lower() for d in (args.doi or (list(failures) if args.retry_failed else list(SEEDS)))))
    if any(not re.fullmatch(r'10\.\d{4,9}/[^\s"<>]+', d) for d in requested):
        parser.error('Invalid DOI')
    if targeted and not requested:
        print('No failed DOIs to retry.'); return
    def fail(doi, stage, exc, topic=''):
        failures[doi] = {'stage': stage, 'error': type(exc).__name__, 'topic': topic}
        save_failures(report, failures)
        print('Skipped:', doi, type(exc).__name__, flush=True)
    def resolved(doi):
        if doi in failures:
            del failures[doi]
            save_failures(report, failures)
    import chromadb
    from sentence_transformers import SentenceTransformer
    ROOT.mkdir(parents=True,exist_ok=True)
    model=SentenceTransformer(MODEL,device='cpu',trust_remote_code=False)
    from chromadb.config import Settings
    client=chromadb.PersistentClient(path=str(ROOT/'chroma'),settings=Settings(anonymized_telemetry=False))
    collection=client.get_or_create_collection(COLLECTION,embedding_function=None,metadata={'hnsw:space':'cosine'})
    candidates={}
    lookup_skipped = 0
    # Targeted mode uses the same identifier and licence checks as a full build,
    # but never discovers or re-embeds unrelated articles.
    for doi in requested:
        topic=SEEDS.get(doi, failures.get(doi, {}).get('topic',''))
        try:
            for r in search(f'DOI:"{doi}" AND OPEN_ACCESS:Y',3):
                if str(r.get('doi','')).lower()==doi: candidates[doi]=(r,topic)
            if doi not in candidates:
                lookup_skipped += 1
                print('Skipped: no open-access record for',doi,flush=True)
        except Exception as exc:
            lookup_skipped += 1
            fail(doi,'lookup',exc,topic)
    for topic,terms in TOPIC_TERMS.items():
        if targeted or not args.per_topic: break
        query='OPEN_ACCESS:Y AND (JOURNAL:"Frontiers in Physiology" OR JOURNAL:"Frontiers in Sports and Active Living" OR JOURNAL:"Frontiers in Psychology") AND (TITLE_ABS:athlete* OR TITLE_ABS:runner* OR TITLE_ABS:endurance) AND ('+' OR '.join('TITLE_ABS:"'+t+'"' for t in terms)+')'
        try:
            for r in search(query,args.per_topic):
                doi=str(r.get('doi','')).lower()
                if doi.startswith('10.3389/'): candidates.setdefault(doi,(r,''))
        except Exception as exc: print('Topic discovery failed:',topic,type(exc).__name__,flush=True)
    indexed=0; skipped=lookup_skipped
    for doi,(r,topic) in candidates.items():
        pmcid=str(r.get('pmcid','')); pmid=str(r.get('pmid') or (r.get('id') if r.get('source')=='MED' else '') or '')
        if not re.fullmatch(r'PMC\d+',pmcid) or not pmid.isdigit() or 'retract' in str(r.get('pubType','')).lower():
            skipped+=1; print('Skipped missing identifiers or retraction:',doi,flush=True); continue
        try:
            stage='full_text'
            raw=fetch(pmcid+'/fullTextXML')
            stage='parse_and_index'
            root=ET.fromstring(raw)
            # JATS uses no namespace normally; tolerate namespaced tags.
            for node in root.iter(): node.tag=node.tag.split('}')[-1]
            license=license_url(root)
            xml_ids={n.get('pub-id-type'):plain(n) for n in root.findall('./front/article-meta/article-id')}
            if xml_ids.get('doi','').lower()!=doi or xml_ids.get('pmid')!=pmid:
                skipped+=1; print('Skipped identity mismatch:',doi,flush=True); continue
            if not license or 'retract' in str(root.attrib.get('article-type','')).lower():
                skipped+=1; print('Skipped license/retraction:',doi,flush=True); continue
            name,url=COLLECTIONS.get(topic,('',''))
            title=plain(root.find('./front/article-meta/title-group/article-title')) or str(r.get('title',''))
            meta={'pmid':pmid,'pmcid':pmcid,'doi':doi,'title':title,'year':str(r.get('pubYear','')),'research_topic':name,'research_topic_url':url,'license':license}
            pairs=list(chunks(root,model.tokenizer))
            if not pairs: skipped+=1; continue
            ids=[hashlib.sha256(f'{doi}:{i}:{section}:{text}'.encode()).hexdigest() for i,(section,text) in enumerate(pairs)]
            # Embedding and storage are local; use text only for vectorization.
            for offset in range(0,len(pairs),32):
                batch=pairs[offset:offset+32]
                docs=[text for _,text in batch]
                vectors=model.encode(docs,normalize_embeddings=True).tolist()
                collection.upsert(ids=ids[offset:offset+32],documents=docs,embeddings=vectors,metadatas=[{**meta,'section':section} for section,_ in batch])
            old=collection.get(where={'doi':doi},include=[]).get('ids',[])
            stale=list(set(old)-set(ids))
            if stale: collection.delete(ids=stale)
            resolved(doi)
            indexed+=1; print(f'Indexed {len(pairs):3} chunks | {title}',flush=True)
        except Exception as exc:
            skipped+=1; fail(doi,stage,exc,topic)
    print(f'Indexed/updated {indexed} articles; skipped {skipped}; total stored chunks: {collection.count()}')
    print('Library:',ROOT)
    print('Outstanding retry DOIs:',len(failures), '| report:',report)
    save_failures(report, failures)
    if not indexed and not collection.count(): raise SystemExit('No articles indexed. Check network and logs.')

if __name__=='__main__': main()
