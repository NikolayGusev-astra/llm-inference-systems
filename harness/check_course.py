"""Validate an isolated course export. No network, no site writes."""
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET

root = Path(__file__).resolve().parents[1]
meta = json.loads((root / '_course.json').read_text(encoding='utf-8'))
chapters = json.loads((root / 'specs/chapters.json').read_text(encoding='utf-8'))
slugs = [c[0] for c in chapters]
assert len(set(slugs)) == len(slugs)
with tempfile.TemporaryDirectory() as dest:
    subprocess.run([sys.executable, str(root / 'harness/integrate_site.py'), '--site', dest], check=True)
    cid = 'courses/llm-inference'
    contents = Path(dest, 'content', cid)
    assert json.loads((contents / '_course.json').read_text()) == meta
    assert sorted(p.stem for p in contents.glob('*.md')) == slugs
    for i, slug in enumerate(slugs):
        page = (contents / (slug + '.md')).read_text(encoding='utf-8')
        assert page.startswith(f'---\nchapter: {i}\nslug: {slug}\n'), slug
        assert page.count('**Навигация по курсу:**') == 1, slug
        nav = page.split('**Навигация по курсу:**')[-1]
        for j in [i-1, i+1]:
            if 0 <= j < len(slugs):
                assert f'/{cid}/{slugs[j]}/' in nav, slug
        assert not re.search(r'\]\(\d\d-[\w-]+\.md\)', page), slug
        for link in re.findall(r'\]\(/courses/llm-inference/([^)/]+)/\)', page):
            assert link in slugs, (slug, link)
        asset = f'{cid}/images/m{slug}.svg'
        assert page.count(f'](/{asset})') == 1, slug
        ET.parse(Path(dest, 'public', asset))
    print('Verified', len(slugs), 'chapters, navigation, SVG and metadata:', meta['version'])
