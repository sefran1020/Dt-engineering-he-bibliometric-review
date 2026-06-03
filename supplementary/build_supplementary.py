# -*- coding: utf-8 -*-
"""Build the Supplementary Material Word document from supplementary_material_v2.md.

Steps:
  1. Extract the four mermaid blocks (Figures S1-S4), render each to PNG with mmdc.
  2. Replace each mermaid block with a captioned image reference.
  3. Convert \\cite{...} -> pandoc [@key] citations (same convention as build_article.py).
  4. Run pandoc with --citeproc, paper.bib and apa.csl -> supplementary_material.docx

Requires: mmdc (mermaid-cli) and pandoc on PATH.
"""
import re, os, subprocess, sys

base = os.path.dirname(os.path.abspath(__file__))
src = os.path.join(base, 'supplementary_material_v2.md')
fig_dir = os.path.join(base, 'supp_figures')
os.makedirs(fig_dir, exist_ok=True)

text = open(src, encoding='utf-8').read()

# --- 1+2. render mermaid blocks in document order, replace with image refs ---
captions = [
    'Figure S1. Two-stage screening pipeline (Stage 1 deterministic + Stage 2 three-agent semantic).',
    'Figure S2. Multi-model consensus pipeline for inductive thematic analysis.',
    'Figure S3. Research Dynamics Manifold (RDM) construction.',
    'Figure S4. Cross-phase triangulation flow.',
]
blocks = re.findall(r'```mermaid(.*?)```', text, flags=re.DOTALL)
print(f'found {len(blocks)} mermaid blocks')
assert len(blocks) == len(captions), f'expected {len(captions)} mermaid blocks, found {len(blocks)}'

mmdc = os.path.join(os.environ.get('APPDATA', ''), 'npm', 'mmdc.cmd')
if not os.path.exists(mmdc):
    mmdc = 'mmdc'

png_paths = []
for i, blk in enumerate(blocks, 1):
    mmd = os.path.join(fig_dir, f'figS{i}.mmd')
    png = os.path.join(fig_dir, f'figS{i}.png')
    open(mmd, 'w', encoding='utf-8').write(blk.strip() + '\n')
    cmd = [mmdc, '-i', mmd, '-o', png, '-b', 'white', '-s', '2']
    print('rendering', os.path.basename(png))
    subprocess.run(cmd, check=True, shell=True)
    png_paths.append(png)

def repl_mermaid(m, _c=iter(zip(captions, png_paths))):
    cap, png = next(_c)
    rel = os.path.relpath(png, base).replace('\\', '/')
    return f'![**{cap}**]({rel}){{width=100%}}'

text = re.sub(r'```mermaid.*?```', repl_mermaid, text, flags=re.DOTALL)

# remove the now-redundant "### Figure S# - ..." headings (caption is on the image)
text = re.sub(r'^### Figure S\d+ .*$', '', text, flags=re.M)

# --- 3. convert \cite{...} -> [@a; @b] ---
def conv_cite(m):
    keys = [k.strip() for k in m.group(1).split(',') if k.strip()]
    return '[' + '; '.join('@' + k for k in keys) + ']'
text = re.sub(r'\\cite\{([^}]*)\}', conv_cite, text)

combined = os.path.join(base, '_supplementary_combined.md')
open(combined, 'w', encoding='utf-8').write(text)

# --- 4. pandoc -> docx ---
out_docx = os.path.join(base, 'supplementary_material.docx')
pandoc_cmd = [
    'pandoc', combined, '-o', out_docx,
    '--citeproc',
    '--bibliography', os.path.join(base, 'paper.bib'),
    '--csl', os.path.join(base, 'apa.csl'),
    '--resource-path', base,
    '-f', 'markdown',
]
print('running pandoc ->', os.path.basename(out_docx))
subprocess.run(pandoc_cmd, check=True, shell=True)
print('DONE:', out_docx)
