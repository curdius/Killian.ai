"""Bounded, read-only PubMed retrieval. Only predefined public queries leave the Mac."""
from __future__ import annotations
import json
import os
import time
import xml.etree.ElementTree as ET
from collections import OrderedDict
from threading import RLock
from urllib.parse import urlencode
from urllib.request import urlopen, Request

# Require both a sports population and topic-specific terminology in title/abstract.
SPORT = '(athlete*[tiab] OR runner*[tiab] OR endurance[tiab] OR ultramarathon*[tiab])'
TOPIC_TERMS = {
    'hrv_recovery': ('heart rate variability', 'HRV', 'resting heart rate'),
    'sleep_recovery': ('sleep', 'sleep deprivation'),
    'training_load': ('training load', 'overreaching', 'overtraining', 'fatigue'),
    'mountain_running': ('trail running', 'mountain running', 'ultramarathon', 'downhill running', 'trail runners', 'mountain athletes', 'ultra-endurance'),
    'intensity_distribution': ('training intensity distribution', 'polarized training', 'threshold training', 'pyramidal training'),
    'strength_recovery': ('strength training', 'resistance training', 'concurrent training', 'muscle damage', 'muscular endurance'),
    'sport_psychology': ('psychological state', 'perceived exertion', 'wellness', 'mindfulness', 'mental fatigue', 'recovery-stress'),
}
TOPICS = {topic: SPORT + ' AND (' + ' OR '.join(f'"{term}"[tiab]' for term in terms) + ') AND hasabstract' for topic, terms in TOPIC_TERMS.items()}



# A deliberately small, hand-verified starter catalogue of Research Topic members.
# DOI lookups use PubMed, not scraped HTML; titles, abstracts and PMIDs come from NCBI.
FRONTIERS_COLLECTIONS = {
    'muscle_recovery': ('Muscle Recovery After Exercise, Training and Competition', 'https://www.frontiersin.org/research-topics/7885/muscle-recovery-after-exercise-training-and-competition-physiological-indicators-and-non-invasive-monitoring-techniques/magazine'),
    'endurance_athletes': ('Who Runs? Recreational Endurance Athletes, Volume I', 'https://www.frontiersin.org/research-topics/9610/community-series-who-runs-psychological-physiological-and-pathophysiological-aspects-of-recreational-endurance-athletes---volume-i/magazine'),
    'training_distribution': ('Training intensity, volume and recovery distribution among elite and recreational endurance athletes', 'https://www.frontiersin.org/research-topics/4444/training-intensity-volume-and-recovery-distribution-among-elite-and-recreational-endurance-athletes/magazine'),
    'sleep_recovery': ('Optimizing Athletic Recovery: The Effects of Recovery Strategies and Sleep on Sports Performance', 'https://www.frontiersin.org/research-topics/63147/optimizing-athletic-recovery-the-effects-of-recovery-strategies-and-sleep-on-sports-performance/magazine'),
}
FRONTIERS_ARTICLES = {
    '10.3389/fphys.2019.00582': ('muscle_recovery', ('hrv_recovery','strength_recovery','training_load')),
    '10.3389/fphys.2019.01189': ('endurance_athletes', ('training_load','mountain_running','sport_psychology')),
    '10.3389/fspor.2019.00070': ('endurance_athletes', ('intensity_distribution',)),
    '10.3389/fphys.2019.01507': ('endurance_athletes', ('mountain_running','sport_psychology')),
    '10.3389/fpsyg.2020.00545': ('endurance_athletes', ('sport_psychology','training_load')),
    '10.3389/fphys.2019.00707': ('training_distribution', ('intensity_distribution',)),
    '10.3389/fphys.2017.00690': ('training_distribution', ('strength_recovery',)),
    '10.3389/fspor.2025.1583058': ('sleep_recovery', ('sleep_recovery','sport_psychology')),
    '10.3389/fspor.2024.1439858': ('sleep_recovery', ('sleep_recovery',)),
}


# Translate an allowlisted research topic into a public literature query (no athlete details).
def curated_query(topic):
    return ' OR '.join(f'"{doi}"[AID]' for doi, (_, topics) in FRONTIERS_ARTICLES.items() if topic in topics)


# Lightweight screening heuristic; a match is not proof of scientific applicability.
def relevance(topic, paper):
    """Conservative lexical screen, not a scientific quality assessment."""
    import re
    title=paper['title'].lower()
    abstract=paper['abstract'].lower()
    both=title+' '+abstract
    if any('retract' in t.lower() for t in paper['publication_types']):
        return None
    if not abstract or re.search(r'multiple sclerosis|parkinson|stroke patients|cancer patients|heart failure|chronic obstructive pulmonary|fibromyalgia|dialysis|diabetes patients', title):
        return None
    if not re.search(r'\b(?:athletes?|runners?|endurance|ultramarathon\w*|skiers?|judoka|basketball players|trained (?:men|women|participants))\b', both):
        return None
    terms=TOPIC_TERMS[topic]
    if not any(t.lower() in both for t in terms):
        return None
    score=3*sum(t.lower() in title for t in terms)+sum(t.lower() in abstract for t in terms)
    score+=2*bool(re.search(r'athlete|runner|endurance|ultramarathon', title))
    score+=bool(any('review' in p.lower() or 'meta-analysis' in p.lower() for p in paper['publication_types']))
    return score

BASE = 'https://eutils.ncbi.nlm.nih.gov/entrez/eutils/'

# Encapsulate remote research requests, rate limiting, response parsing and caching.
class PubMedTool:
    def __init__(self):
        self._lock = RLock()
        self._cache = OrderedDict()
        self._last = 0.0

    def _request(self, endpoint, **params):
        params.update(db='pubmed', tool='killian_personal_coach')
        # Optional NCBI credentials are never put into tool traces.
        for field, env in [('email', 'NCBI_EMAIL'), ('api_key', 'NCBI_API_KEY')]:
            if os.environ.get(env):
                params[field] = os.environ[env]
        time.sleep(max(0, .4 - (time.monotonic() - self._last)))
        self._last = time.monotonic()
        url = BASE + endpoint + '?' + urlencode(params)
        with urlopen(Request(url, headers={'User-Agent': 'KillianPersonalCoach/1.0'}), timeout=20) as response:
            data = response.read(2_000_001)
        if len(data) > 2_000_000:
            raise ValueError('PubMed response too large')
        return data

    def search(self, topic: str) -> dict:
        if topic not in TOPICS:
            raise ValueError('Unknown public research topic')
        query = TOPICS[topic]
        with self._lock:
            saved = self._cache.get(topic)
            if saved and time.monotonic() - saved[0] < 86400:
                return {**saved[1], 'cached': True}
            data = json.loads(self._request('esearch.fcgi', term=query, retmode='json', retmax=12, sort='relevance'))
            search = data['esearchresult']
            if search.get('errorlist'):
                raise ValueError('PubMed reported a search error')
            ids = [str(x) for x in search.get('idlist', []) if str(x).isdigit()][:12]
            collection_query = curated_query(topic)
            collection_error = False
            collection_ids = []
            if collection_query:
                try:
                    matches = json.loads(self._request('esearch.fcgi', term=collection_query, retmode='json', retmax=8))['esearchresult']
                    if matches.get('errorlist'):
                        raise ValueError('Collection search error')
                    collection_ids = [str(x) for x in matches.get('idlist', []) if str(x).isdigit()][:8]
                except Exception:
                    collection_error = True  # broader PubMed search remains available
            ids = list(dict.fromkeys(ids + collection_ids))
            papers = []
            if ids:
                raw = self._request('efetch.fcgi', id=','.join(ids), retmode='xml')
                root = ET.fromstring(raw)
                if root.find('.//ERROR') is not None:
                    raise ValueError('PubMed reported a retrieval error')
                for article in root.findall('./PubmedArticle'):
                    pmid = article.findtext('./MedlineCitation/PMID', '')
                    if pmid not in ids:
                        continue
                    meta = article.find('./MedlineCitation/Article')
                    if meta is None:
                        continue
                    def text(node):
                        return ' '.join(''.join(node.itertext()).split()) if node is not None else ''
                    abstract = ' '.join((a.get('Label', '') + ': ' if a.get('Label') else '') + text(a) for a in meta.findall('./Abstract/AbstractText'))
                    papers.append({'pmid': pmid, 'title': text(meta.find('ArticleTitle')), 'journal': text(meta.find('Journal/Title')), 'year': meta.findtext('Journal/JournalIssue/PubDate/Year') or meta.findtext('Journal/JournalIssue/PubDate/MedlineDate') or '', 'publication_types': [text(p) for p in meta.findall('./PublicationTypeList/PublicationType')], 'abstract': abstract[:3500], 'abstract_truncated': len(abstract)>3500, 'url': 'https://pubmed.ncbi.nlm.nih.gov/'+pmid+'/'})
                    doi = next((text(n).lower() for n in article.findall('./PubmedData/ArticleIdList/ArticleId') if n.get('IdType') == 'doi'), '')
                    if doi in FRONTIERS_ARTICLES:
                        collection, _ = FRONTIERS_ARTICLES[doi]
                        name, url = FRONTIERS_COLLECTIONS[collection]
                        papers[-1].update(doi=doi, research_topic=name, research_topic_url=url)
            ranked=[]
            excluded=[]
            for paper in papers:
                score=relevance(topic,paper)
                if score is None:
                    excluded.append({'pmid':paper['pmid'],'title':paper['title'],'reason':'Did not pass population/topic screen or lacks abstract'})
                else:
                    ranked.append((score,paper))
            ranked.sort(key=lambda pair:pair[0],reverse=True)
            selected = [p for _,p in ranked[:3]]
            # Prefer a curated article only when its lexical relevance is close to
            # the last selected general result. Never use publisher as quality proxy.
            curated = next(((score,p) for score,p in ranked if p.get('research_topic') and topic in FRONTIERS_ARTICLES[p['doi']][1]), None)
            if curated and len(selected) == 3 and not any(p.get('research_topic') for p in selected) and curated[0] >= ranked[2][0] - 1:
                selected[-1] = curated[1]
            result = {'topic':topic,'query':query,'frontiers_query':collection_query,'frontiers_lookup_failed':collection_error,'frontiers_candidates':len(collection_ids),'papers':selected,'candidate_count':len(papers),'excluded':excluded,'eligible_not_selected':len(ranked[3:]),'cached':False}
            self._cache[topic] = (time.monotonic(), result)
            self._cache.move_to_end(topic)
            while len(self._cache)>20:
                self._cache.popitem(last=False)
            return result
