import json
import re

with open('formulas/meta.json', encoding='utf-8') as f:
    meta = json.load(f)

DOCS = {
    '2026-10-23-技术交底书-专利③-遥感问答聚类切片知识库构建方法.md': {
        'map': {
            0: 'kb_D', 1: 'kb_encode', 2: 'kb_objective',
            3: 'kb_sizebounds', 4: 'kb_slice', 5: 'kb_set',
            20: 'kb_objective', 21: 'kb_sizebounds',
        },
        'figures': '''## 五、附图说明

**图 1 聚类切片构建整体流程图**

![](images/kb_flow.png){width=6.2in}

图 1 展示了“问答文本输入→语义编码→带约束聚类→簇内切片→增量入库”的完整链路。

**图 2 语义切片生成过程示意图**

![](images/kb_slice.png){width=5.8in}

图 2 展示了簇内每 5 条问答对生成一个切片、切片重新编码、切片 ID 编码簇号的关系。
''',
    },
    '2026-10-23-技术交底书-专利②-隶属度驱动的遥感问答意图识别与分阶段检索方法.md': {
        'map': {
            0: 'ret_center', 1: 'ret_center_index', 2: 'ret_cosine',
            3: 'ret_membership', 4: 'ret_set',
            20: 'ret_center', 21: 'ret_membership',
        },
        'figures': '''## 五、附图说明

**图 1 隶属度驱动的三阶段检索架构**

![](images/retrieval_arch.png){width=5.8in}

图 1 中 0.25 为归属阈值 fit_threshold；温度系数 tau 取 0.02。

**图 2 主智能体处理流程时序图**

![](images/mainagent_flow.png){width=5.8in}

图 2 展示了语义编码、三阶段检索、语义补全、Prompt 构造与视觉推理的调用顺序。
''',
    },
}


def width_for(name):
    w = meta[name]['width_in'] * 1.2
    return min(5.3, max(1.2, w))


for path, cfg in DOCS.items():
    s = open(path, encoding='utf-8').read()

    # Replace formula fenced blocks by index
    out = []
    last = 0
    idx = 0
    for m in re.finditer(r'```([^\n]*)\n(.*?)```', s, re.S):
        out.append(s[last:m.start()])
        if idx in cfg['map']:
            name = cfg['map'][idx]
            out.append('\n![](formulas/%s.png){width=%.2fin}\n' % (name, width_for(name)))
        else:
            out.append(m.group(0))
        last = m.end()
        idx += 1
    out.append(s[last:])
    s = ''.join(out)

    # Replace the figure section
    s = re.sub(r'## 五、附图说明\n.*?(?=\n## )', cfg['figures'], s, flags=re.S)

    open(path, 'w', encoding='utf-8').write(s)
    print('rewritten', path, 'formula blocks:', idx)
