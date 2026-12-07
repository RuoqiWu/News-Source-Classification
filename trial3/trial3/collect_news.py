"""Bounded, polite crawler of publisher listing pages and declared sitemaps.
Standard library only. Does not bypass restrictions or fetch article bodies.
"""
import argparse,csv,gzip,json,re,time,hashlib
from pathlib import Path
from collections import Counter,deque
from datetime import datetime,timezone
from html.parser import HTMLParser
from urllib.parse import urljoin,urlsplit,urlunsplit
from urllib.request import Request,urlopen
from urllib.error import HTTPError,URLError
from urllib.robotparser import RobotFileParser
import xml.etree.ElementTree as ET
from preprocess import read_urls,parse_url
from data_utils import key
UA='CIS519CourseProject/1.0'
SECTIONS={'foxnews.com':['politics','us','world','health','science','tech','sports','entertainment','media'],
          'nbcnews.com':['politics','us-news','world','health','business','tech-media','sports','culture-matters']}
class Links(HTMLParser):
    def __init__(self):super().__init__();self.links=[]
    def handle_starttag(self,tag,attrs):
        if tag=='a':
            u=dict(attrs).get('href')
            if u:self.links.append(u)
def canonical(url,base):
    p=urlsplit(urljoin(base,url))
    if p.scheme not in ['http','https']:return ''
    return urlunsplit(('https',p.netloc.lower(),p.path.rstrip('/'),'',''))
def article(u,domain):
    p=urlsplit(u);parts=[s for s in p.path.split('/') if s]
    if p.hostname not in [domain,'www.'+domain] or len(parts)<2:return False
    if parts[0] in ['video','videos','live-blog','live-news','slideshow','tag','tags','author','person','category','games','story','stories']:return False
    tail=parts[-1]
    if domain=='nbcnews.com':return bool(re.search(r'-(?:rcna|ncna|n)\d+$',tail))
    return tail.count('-')>=3 and not tail.endswith(('.jpg','.png','.xml'))
def main():
    p=argparse.ArgumentParser();p.add_argument('--base-csv',required=True);p.add_argument('--output-dir',default='collected');p.add_argument('--per-source',type=int,default=500);p.add_argument('--max-pages',type=int,default=40);p.add_argument('--delay',type=float,default=2.);a=p.parse_args()
    if a.per_source<1 or a.max_pages<1:raise ValueError('Counts must be positive')
    out=Path(a.output_dir);out.mkdir(parents=True,exist_ok=True)
    excluded={key(parse_url(u)[0]) for u in read_urls(a.base_csv)};seen_titles=set(excluded);rows=[];events=[]
    def log(**kw):events.append(dict(time=datetime.now(timezone.utc).isoformat(),**kw))
    def raw(u):
        with urlopen(Request(u,headers={'User-Agent':UA,'Accept':'text/html,application/xml,text/xml'}),timeout=25) as r:
            b=r.read(12_000_001)
            if len(b)>12_000_000:raise ValueError('Response exceeds 12MB cap')
            if b.startswith(b'\x1f\x8b'):b=gzip.decompress(b)
            return b.decode('utf-8',errors='replace')
    def save():
        with open(out/'url_new.csv','w',newline='',encoding='utf-8') as f:
            w=csv.writer(f);w.writerow(['url']);w.writerows([[r['url']] for r in rows])
        with open(out/'collection_details.csv','w',newline='',encoding='utf-8') as f:
            w=csv.DictWriter(f,fieldnames=['url','label','section','headline_from_url','found_on','collected_at']);w.writeheader();w.writerows(rows)
        (out/'collection_log.json').write_text(json.dumps(events,indent=2))
    try:
        for domain,sections in SECTIONS.items():
            home='https://www.'+domain;rob=home+'/robots.txt';rp=RobotFileParser();rp.set_url(rob)
            try:rt=raw(rob);rp.parse(rt.splitlines());log(url=rob,status='robots_loaded')
            except Exception as e:log(url=rob,status='robots_unavailable',error=str(e));print(f'{domain}: cannot read robots.txt; skipped: {e}',flush=True);continue
            queue=deque([home]+[home+'/'+s for s in sections]);visited=set();section_counts=Counter();n=0
            for sm in rp.site_maps() or []:
                if urlsplit(sm).hostname in [domain,'www.'+domain]:queue.append(sm)
            delay=max(2.,a.delay,float(rp.crawl_delay(UA) or rp.crawl_delay('*') or 0));time.sleep(delay)
            while queue and len(visited)<a.max_pages and n<a.per_source:
                u=queue.popleft()
                if u in visited:continue
                visited.add(u)
                if not rp.can_fetch(UA,u):log(url=u,status='robots_disallowed');continue
                try:
                    time.sleep(delay);body=raw(u);log(url=u,status='downloaded')
                except HTTPError as e:
                    log(url=u,status=e.code)
                    if e.code in [401,403,429]:print(f'{domain}: HTTP {e.code}; stopping this source, no bypass.',flush=True);break
                    continue
                except Exception as e:log(url=u,status='error',error=str(e));continue
                is_xml=body.lstrip().startswith('<?xml') or '<urlset' in body[:1000] or '<sitemapindex' in body[:1000]
                if is_xml:
                    try:
                        root=ET.fromstring(body);links=[e.text.strip() for e in root.iter() if e.tag.split('}')[-1]=='loc' and e.text]
                        index=root.tag.split('}')[-1]=='sitemapindex'
                    except ET.ParseError:continue
                else:
                    parser=Links();parser.feed(body);links=parser.links;index=False
                for link in links:
                    v=urljoin(u,link) if index else canonical(link,u)
                    if not v or urlsplit(v).hostname not in [domain,'www.'+domain]:continue
                    if index:
                        if v not in visited and len(queue)<300:queue.append(v)
                        continue
                    if not article(v,domain):continue
                    text,label=parse_url(v);k=key(text);section=urlsplit(v).path.split('/')[1]
                    if len(k.split())<4 or not label or k in seen_titles:continue
                    # Avoid one shopping or editorial section dominating a source.
                    cap=max(1,int(a.per_source*(.1 if section=='select' else .4)))
                    if section_counts[section]>=cap:continue
                    rows.append(dict(url=v,label=label,section=section,headline_from_url=text,found_on=u,collected_at=datetime.now(timezone.utc).isoformat()))
                    seen_titles.add(k);section_counts[section]+=1;n+=1
                    if n>=a.per_source:break
                save();print(f'{domain}: {n} new links; visited {len(visited)} pages',flush=True)
            log(source=domain,collected=n,sections=dict(section_counts));print(f'{domain}: finished with {n} links.',flush=True)
    finally:save()
    report=dict(rows=len(rows),by_source=dict(Counter(r['label'] for r in rows)),by_section=dict(Counter(r['label']+'/'+r['section'] for r in rows)),base_sha256=hashlib.sha256(Path(a.base_csv).read_bytes()).hexdigest(),note='Candidate article URLs collected from publisher pages/sitemaps. Exact normalized base titles excluded. Manually inspect samples; article bodies not downloaded. No count guarantee.')
    (out/'summary.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2),flush=True)
if __name__=='__main__':main()
