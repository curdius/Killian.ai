"""Local coaching retrieval, deliberately separate from peer-reviewed evidence."""
from __future__ import annotations
import os
from killian.tools.literature_tool import ROOT, MODEL

COLLECTION = 'coaching_minilm_v1'

class CoachingTool:
    def __init__(self, literature):
        # Share the existing embedding model, Chroma client and lock: no second
        # copy of MiniLM in memory while the local LLM is running.
        self.library = literature

    def _collection(self):
        if self.library._client is None:
            import chromadb
            from chromadb.config import Settings
            self.library._client = chromadb.PersistentClient(path=str(ROOT/'chroma'),settings=Settings(anonymized_telemetry=False))
        return self.library._client.get_collection(COLLECTION, embedding_function=None)

    def available(self):
        if os.environ.get('KILLIAN_COACHING_ENABLED','1') == '0' or not (ROOT/'chroma'/'chroma.sqlite3').exists():
            return False
        with self.library._lock:
            try:
                return self._collection().count() > 0
            except Exception:
                return False

    def search(self, query):
        # Free-form query is local only; no request to the publisher or PubMed.
        if not isinstance(query,str) or not query.strip() or len(query)>500:
            raise ValueError('Expected a short coaching query')
        with self.library._lock:
            collection = self._collection()
            count = collection.count()
            result = {'query':query,'indexed_chunks':count,'articles':[],'hits':[]}
            if not count: return result
            if self.library._model is None:
                from sentence_transformers import SentenceTransformer
                self.library._model = SentenceTransformer(MODEL,device='cpu',local_files_only=True,trust_remote_code=False)
            vector = self.library._model.encode([query],normalize_embeddings=True).tolist()
            rows = collection.query(query_embeddings=vector,n_results=min(count,20),include=['documents','metadatas','distances'])
            grouped = {}
            for doc,meta,distance in zip(rows['documents'][0],rows['metadatas'][0],rows['distances'][0]):
                score = round(1-float(distance),4)
                if score < .30: continue
                sid = meta['source_id']
                if sid not in grouped and len(grouped)>=3: continue
                article = grouped.setdefault(sid,{k:meta[k] for k in ('source_id','title','publisher','filename','date') if k in meta} | {'source':'coaching_pdf','passages':[]})
                if len(article['passages'])>=2 or len(result['hits'])>=5: continue
                passage = {'section':meta['section'],'page':meta['page'],'text':doc,'cosine_similarity':score}
                article['passages'].append(passage)
                result['hits'].append({'source_id':sid,'title':meta['title'],**passage})
            result['articles']=list(grouped.values())
            return result
