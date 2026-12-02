"""Experiment 03 - Multilingual embeddings + HDBSCAN + excerpt retrieval.

Questions:
1. Which multilingual model best retrieves the right transcript excerpt from
   Portuguese comments (which rarely repeat the excerpt's words)?
2. Does HDBSCAN (scikit-learn) separate comments by topic and isolate generic
   comments ("ótimo episódio") as noise?
3. Which similarity range separates correct matches from forced ones
   (to calibrate ``semantic.min_similarity``)?

Data: synthetic and controlled (known ground truth), in Portuguese.

Usage:
    .venv/bin/python experiments/exp03_embeddings_clustering.py [model ...]
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.cluster import HDBSCAN
from sklearn.metrics import adjusted_rand_score

OUT = Path(__file__).parent / "output"

PASSAGES = {
    "ia": "Então, a inteligência artificial generativa vai mudar a forma como a gente "
    "trabalha. Modelos de linguagem já escrevem código, resumem documentos e respondem "
    "clientes. A questão é quem vai ser substituído e quem vai aprender a usar essas "
    "ferramentas para ficar mais produtivo.",
    "financas": "O grande erro das pessoas é não ter reserva de emergência. Antes de "
    "investir em ações, você precisa ter seis meses de custo de vida guardado em algo "
    "líquido, tipo Tesouro Selic. Depois disso, sim, dá para pensar em renda variável e "
    "em juros compostos no longo prazo.",
    "saude": "Eu passei a dormir oito horas por noite e mudou tudo. O sono é quando o "
    "cérebro consolida memória e o corpo se recupera. Cortei o café depois das quatro "
    "da tarde e parei de usar o celular na cama, e a ansiedade diminuiu muito.",
    "infancia": "Eu cresci no interior, a gente não tinha dinheiro nem para o ônibus. "
    "Minha mãe trabalhava de faxineira e me levava junto. Foi ali que eu aprendi o valor "
    "do trabalho, vendo ela acordar às cinco da manhã todo santo dia.",
    "futebol": "Aquela final de 2002 eu assisti chorando. O Ronaldo voltando de lesão, "
    "todo mundo duvidando dele, e ele faz os dois gols contra a Alemanha. Para mim foi o "
    "maior momento da história da seleção.",
}

COMMENTS = {
    "ia": [
        "Fiquei com medo dessa parte da IA substituindo empregos",
        "A discussão sobre inteligência artificial foi a melhor do episódio",
        "Sou programador e concordo, o chatgpt já escreve metade do meu código",
        "Quem não aprender a usar IA vai ficar pra trás mesmo",
        "Esse ponto sobre os modelos de linguagem atendendo clientes é assustador",
        "Nunca tinha pensado na IA como ferramenta de produtividade dessa forma",
    ],
    "financas": [
        "Reserva de emergência primeiro, depois investir. Conselho de ouro",
        "Tesouro Selic é o básico que ninguém ensina na escola",
        "Eu comecei a investir sem reserva e me ferrei, ele está certo",
        "A parte dos juros compostos devia ser obrigatória pra todo mundo",
        "Seis meses de custo de vida guardado, anotado!",
    ],
    "saude": [
        "Depois desse papo sobre sono vou largar o celular na cama",
        "Dormir bem mudou minha vida também, a ansiedade caiu muito",
        "Cortar o café à tarde funciona demais, testei",
        "A explicação sobre o cérebro consolidando memória durante o sono foi top",
        "Preciso dormir oito horas urgente kkkk",
    ],
    "infancia": [
        "Chorei com a história da mãe dele trabalhando de faxineira",
        "Que trajetória, saiu do interior sem dinheiro nem pro ônibus",
        "Me identifiquei muito, minha mãe também acordava às 5 pra trabalhar",
        "A parte da infância dele foi emocionante demais",
    ],
    "futebol": [
        "O Ronaldo em 2002 é inesquecível mesmo",
        "Também chorei naquela final contra a Alemanha",
        "Maior momento da seleção sem dúvida, os dois gols do fenômeno",
        "Lembro de assistir a final de 2002 com meu pai",
    ],
    "_generico": [
        "Melhor episódio do ano!",
        "Que convidado incrível, parabéns pelo trabalho",
        "Traz ele de novo por favor",
        "Primeiro comentário",
        "Assisti tudo de uma vez, muito bom",
        "Vocês são demais, sigo o canal há anos",
    ],
}

MODELS = [
    "sentence-transformers/paraphrase-multilingual-mpnet-base-v2",
    "intfloat/multilingual-e5-base",
    "BAAI/bge-m3",
]

PREFIX = {"intfloat/multilingual-e5-base": ("query: ", "passage: ")}


def evaluate(model_name: str) -> dict[str, object]:
    from sentence_transformers import SentenceTransformer

    t0 = time.perf_counter()
    model = SentenceTransformer(model_name, device="cuda")
    load_s = time.perf_counter() - t0
    qp, pp = PREFIX.get(model_name, ("", ""))
    topics = list(PASSAGES)
    p_emb = model.encode([pp + PASSAGES[t] for t in topics], normalize_embeddings=True)

    texts, labels = [], []
    for label, cs in COMMENTS.items():
        texts += cs
        labels += [label] * len(cs)
    t1 = time.perf_counter()
    c_emb = model.encode([qp + c for c in texts], normalize_embeddings=True)
    enc_s = time.perf_counter() - t1

    sims = c_emb @ p_emb.T
    best = sims.argmax(axis=1)
    topical = [i for i, lab in enumerate(labels) if lab != "_generico"]
    generic = [i for i, lab in enumerate(labels) if lab == "_generico"]
    acc = float(np.mean([topics[best[i]] == labels[i] for i in topical]))
    correct_sims = [float(sims[i, topics.index(labels[i])]) for i in topical]
    generic_best = [float(sims[i].max()) for i in generic]

    # cluster level: topic centroid -> excerpt
    centroid_hits, centroid_sims, centroid_margins = 0, [], []
    for t in topics:
        idx = [i for i, lab in enumerate(labels) if lab == t]
        c = c_emb[idx].mean(axis=0)
        c /= np.linalg.norm(c)
        s = p_emb @ c
        order = np.argsort(-s)
        centroid_hits += topics[order[0]] == t
        centroid_sims.append(float(s[order[0]]))
        centroid_margins.append(float(s[order[0]] - s[order[1]]))
    g = c_emb[generic].mean(axis=0)
    g /= np.linalg.norm(g)
    gs = np.sort(p_emb @ g)[::-1]

    hdb = HDBSCAN(min_cluster_size=3, metric="euclidean").fit(c_emb)
    ari = adjusted_rand_score(labels, hdb.labels_)
    noise_generic = float(np.mean([hdb.labels_[i] == -1 for i in generic]))

    return {
        "model": model_name,
        "dim": int(c_emb.shape[1]),
        "load_s": round(load_s, 1),
        "encode_s": round(enc_s, 3),
        "comment_to_passage_acc": round(acc, 3),
        "correct_sim_mean": round(float(np.mean(correct_sims)), 3),
        "correct_sim_min": round(float(np.min(correct_sims)), 3),
        "generic_best_sim_mean": round(float(np.mean(generic_best)), 3),
        "centroid_acc": f"{centroid_hits}/{len(topics)}",
        "centroid_sim_min": round(min(centroid_sims), 3),
        "centroid_margin_min": round(min(centroid_margins), 3),
        "generic_centroid_best_sim": round(float(gs[0]), 3),
        "generic_centroid_margin": round(float(gs[0] - gs[1]), 3),
        "hdbscan_clusters": int(hdb.labels_.max() + 1),
        "hdbscan_ari": round(float(ari), 3),
        "hdbscan_generic_as_noise": round(noise_generic, 3),
    }


def main() -> None:
    OUT.mkdir(exist_ok=True)
    results = []
    for m in sys.argv[1:] or MODELS:
        try:
            r = evaluate(m)
        except Exception as exc:
            r = {"model": m, "error": repr(exc)}
        results.append(r)
        print(json.dumps(r, ensure_ascii=False), flush=True)
    (OUT / "exp03_results.json").write_text(json.dumps(results, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
