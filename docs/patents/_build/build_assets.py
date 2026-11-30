import os
import json
import shutil
import subprocess
import fitz

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(BASE)

FORMULA_DIR = 'formulas'
IMAGE_DIR = 'images'
os.makedirs(FORMULA_DIR, exist_ok=True)
os.makedirs(IMAGE_DIR, exist_ok=True)

THESIS_PIC = r'C:\Users\戴威\Desktop\study\毕设\意图识别\毕业论文\面向意图识别的遥感问答语义补全研究-戴威-ZF2221119\pic'

images = {
    'kb_flow.png': os.path.join(THESIS_PIC, 'chap_Clustering slice knowledge base', '1.png'),
    'kb_slice.png': os.path.join(THESIS_PIC, 'chap_Clustering slice knowledge base', '2.png'),
    'retrieval_arch.png': os.path.join(THESIS_PIC, 'chap_Membership-driven dual-path hybrid retrieval', '1.png'),
    'mainagent_flow.png': os.path.join(THESIS_PIC, 'chap_Prototype system design and development', '3.png'),
}

for name, src in images.items():
    dst = os.path.join(IMAGE_DIR, name)
    shutil.copyfile(src, dst)
    print('copied', dst)

formulas = {
    'kb_D': r"D=\{(q_i,a_i)\}_{i=1}^{N}",
    'kb_encode': r"""\begin{aligned}
t_i &= q_i\oplus a_i\\
z_i &= E(t_i),\quad z_i\in\mathbb{R}^{d}\\
Z &= \{z_1,z_2,\ldots,z_N\}
\end{aligned}""",
    'kb_objective': r"""\min\sum_{k=1}^{K}\sum_{z_i\in C_k}\left\|z_i-\mu_k\right\|^{2}
\quad\text{s.t.}\quad
\text{size}_{\min}\le |C_k|\le\text{size}_{\max},\ \forall k\in\{1,\ldots,K\}""",
    'kb_sizebounds': r"""\begin{aligned}
\text{base\_size} &= \max(1,\lfloor N/K\rfloor)\\
\text{remainder} &= N\bmod K\\
\text{size}_{\min} &= \text{base\_size}\\
\text{size}_{\max} &= \text{base\_size}+1\quad(\text{remainder}>0)\\
\text{size}_{\max} &= \max(\text{size}_{\max},\text{size}_{\min})
\end{aligned}""",
    'kb_slice': r"""\begin{aligned}
\mathrm{Slice}_j &= \{(q_i,a_i)\}_{i=1}^{s}\\
T_j &= \bigoplus_{i=1}^{s}(q_i,a_i)\\
v_j &= E(T_j)
\end{aligned}""",
    'kb_set': r"K=\{(v_j,T_j,id_j)\}_{j=1}^{M}",
    'ret_center': r"c_C=\frac{1}{n}\sum_{i=1}^{n}v_i",
    'ret_center_index': r"H=\{c_C\}_{C\in\mathcal{C}}\in\mathbb{R}^{50\times d}",
    'ret_cosine': r"r_C=q\cdot c_C",
    'ret_membership': r"\mu_C=\frac{\exp(r_C/\tau)}{\sum_{C'\in\mathcal{C}}\exp(r_{C'}/\tau)}",
    'ret_set': r"S=\{C\mid \mu_C\ge \theta\}",
}

PREAMBLE = r'''\documentclass[border=3pt,12pt]{standalone}
\usepackage{amsmath,amssymb}
\begin{document}
$\displaystyle
%s
$
\end{document}
'''

meta = {}
for name, formula in formulas.items():
    tex_path = os.path.join(FORMULA_DIR, name + '.tex')
    with open(tex_path, 'w', encoding='utf-8') as f:
        f.write(PREAMBLE % formula)
    subprocess.run(
        ['pdflatex', '-interaction=nonstopmode', '-halt-on-error',
         '-output-directory', FORMULA_DIR, tex_path.replace('\\', '/')],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    pdf_path = os.path.join(FORMULA_DIR, name + '.pdf')
    doc = fitz.open(pdf_path)
    page = doc[0]
    pix = page.get_pixmap(dpi=600, alpha=False)
    png_path = os.path.join(FORMULA_DIR, name + '.png')
    pix.save(png_path)
    width_in = page.rect.width / 72.0
    height_in = page.rect.height / 72.0
    meta[name] = {'width_in': round(width_in, 2), 'height_in': round(height_in, 2)}
    print('rendered', name, meta[name])
    doc.close()

with open(os.path.join(FORMULA_DIR, 'meta.json'), 'w', encoding='utf-8') as f:
    json.dump(meta, f, ensure_ascii=False, indent=2)
print('done')
