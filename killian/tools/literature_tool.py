"""Local, read-only scientific retrieval. No personal data is embedded or sent out."""
from pathlib import Path
import os
import re
os.environ.setdefault('HF_HUB_DISABLE_TELEMETRY','1')
os.environ.setdefault('ANONYMIZED_TELEMETRY','False')
from threading import RLock
from killian.tools.pubmed_tool import TOPICS

ROOT = Path(os.environ.get('KILLIAN_LIBRARY_DIR', str(Path.home()/'.config/garmin/literature'))).expanduser()
MODEL = 'sentence-transformers/all-MiniLM-L6-v2'
COLLECTION = 'sport_science_minilm_v1'
QUERIES = {
    'hrv_recovery': 'Heart rate variability monitoring resting heart rate endurance athletes recovery daily training prescription individual baseline',
    'sleep_recovery': 'Sleep duration sleep quality deprivation recovery endurance athletes exercise performance',
    'training_load': 'Endurance runners training load fatigue recovery overreaching monitoring wellness',
    'mountain_running': 'Trail mountain ultramarathon running downhill eccentric muscle damage fatigue recovery uphill endurance',
    'intensity_distribution': 'Endurance training intensity distribution polarized pyramidal threshold low intensity recreational runners',
    'strength_recovery': 'Strength resistance training concurrent endurance runners muscular fatigue recovery exercise',
    'sport_psychology': 'Endurance running perceived exertion psychological fatigue motivation recovery stress wellness',
}

# Read-only vector retriever: open the same persistent collection used by the ingestion script.
class LiteratureTool:
    def __init__(self):
        self._lock = RLock()
        self._model = None
        self._client = None

    # Embed a generic research topic, retrieve nearby vectors, then group passages by paper.
    def search(self, topic):
        if topic not in TOPICS:
            raise ValueError('Unknown research topic')
        query = QUERIES[topic]
        result = {'topic':topic,'query':query,'papers':[], 'hits':[], 'available':False}
        if not (ROOT/'chroma'/'chroma.sqlite3').exists():
            return {**result,'reason':'Local library not built; run build_literature.py first.'}
        with self._lock:
            import chromadb
            from sentence_transformers import SentenceTransformer
            if self._client is None:
                from chromadb.config import Settings
                self._client = chromadb.PersistentClient(path=str(ROOT/'chroma'),settings=Settings(anonymized_telemetry=False))
            collection = self._client.get_collection(COLLECTION, embedding_function=None)
            count = collection.count()
            result.update(available=True, indexed_chunks=count)
            if not count:
                return result
            if self._model is None:
                self._model = SentenceTransformer(MODEL, device='cpu', local_files_only=True, trust_remote_code=False)
            vector = self._model.encode([query], normalize_embeddings=True).tolist()
            response = collection.query(query_embeddings=vector,n_results=min(24,count),include=['documents','metadatas','distances'])
            papers = {}
            for doc, meta, dist in zip(response['documents'][0],response['metadatas'][0],response['distances'][0]):
                score = round(1-float(dist),4)
                pmid = str(meta.get('pmid',''))
                if not re.fullmatch(r'\d+',pmid) or score < .35 or re.search(r'multiple sclerosis|parkinson|stroke patients|cancer patients|heart failure|dialysis',meta.get('title',''),re.I):
                    continue
                if pmid not in papers and len(papers) >= 3:
                    continue
                p = papers.setdefault(pmid, {k:meta[k] for k in ('pmid','pmcid','doi','title','year','research_topic','research_topic_url','license') if k in meta} | {'url':'https://pubmed.ncbi.nlm.nih.gov/'+pmid+'/', 'source':'local_full_text', 'passages':[]})
                if len(p['passages']) >= 2:
                    continue
                passage = {'section':meta['section'],'text':doc,'cosine_similarity':score}
                p['passages'].append(passage)
                result['hits'].append({'pmid':pmid,'title':meta['title'],**passage})
            result['papers']=list(papers.values())
            result['reason']='Cosine similarity is a retrieval heuristic, not evidence quality.'
            return result
