#!/usr/bin/env python3
from __future__ import annotations

import argparse
import gc
import json
import os
import re
import time
from pathlib import Path

import numpy as np
import torch
from sentence_transformers import CrossEncoder, SentenceTransformer
from tqdm.auto import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer


def read_jsonl(path: Path):
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def dump_json(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def load_cfg(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def cuda_cleanup(*objects):
    for obj in objects:
        del obj
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def context_text(row):
    meta = row.get("metadata") or {}
    tags = " ".join(str(x) for x in [meta.get("doc_type"), meta.get("doc_number"), meta.get("doc_year")] if x)
    return "\n".join(x for x in [row.get("document_name", ""), tags, row.get("section", ""), row.get("text", "")] if x)


def count_lines(path: Path):
    with path.open("rb") as f:
        return sum(1 for _ in f)


def embed(args, cfg):
    data, work = args.data, args.work
    contexts = data / "context_chunks.jsonl"
    work.mkdir(parents=True, exist_ok=True)
    state_path = work / "embed_state.json"
    meta_path = work / "context_embeddings.json"
    emb_path = work / "context_embeddings.f16"
    offsets_path = work / "context_offsets.npy"
    state = json.loads(state_path.read_text()) if state_path.exists() else {"done": 0}

    model = SentenceTransformer(cfg["embedding_model"], device="cuda", trust_remote_code=True)
    model.max_seq_length = cfg["embedding_max_length"]
    dim = model.get_sentence_embedding_dimension()
    total = count_lines(contexts)
    if not emb_path.exists():
        arr = np.memmap(emb_path, dtype=np.float16, mode="w+", shape=(total, dim))
        del arr
    embs = np.memmap(emb_path, dtype=np.float16, mode="r+", shape=(total, dim))
    offsets = np.zeros(total, dtype=np.int64) if not offsets_path.exists() else np.load(offsets_path)
    done = int(state["done"])
    batch_size = cfg["embedding_batch_size"]
    batch, indices = [], []

    with contexts.open("rb") as f, tqdm(total=total, initial=done, desc="Embedding contexts") as bar:
        i = 0
        while True:
            pos = f.tell()
            raw = f.readline()
            if not raw:
                break
            if i < done:
                i += 1
                continue
            row = json.loads(raw)
            offsets[i] = pos
            batch.append(context_text(row))
            indices.append(i)
            i += 1
            if len(batch) >= batch_size:
                vec = model.encode(batch, batch_size=batch_size, normalize_embeddings=True,
                                   convert_to_numpy=True, show_progress_bar=False)
                embs[indices] = vec.astype(np.float16)
                embs.flush()
                np.save(offsets_path, offsets)
                dump_json(state_path, {"done": i, "total": total, "dim": dim})
                bar.update(len(batch)); batch, indices = [], []
        if batch:
            vec = model.encode(batch, batch_size=batch_size, normalize_embeddings=True,
                               convert_to_numpy=True, show_progress_bar=False)
            embs[indices] = vec.astype(np.float16)
            embs.flush(); np.save(offsets_path, offsets)
            dump_json(state_path, {"done": total, "total": total, "dim": dim})
            bar.update(len(batch))

    dump_json(meta_path, {"rows": total, "dim": dim, "dtype": "float16", "model": cfg["embedding_model"]})
    for split in ("public", "train"):
        rows = list(read_jsonl(data / f"{split}_clean.jsonl"))
        queries = ["Truy vấn pháp luật: " + r["question"] for r in rows]
        vec = model.encode(queries, batch_size=batch_size, normalize_embeddings=True,
                           convert_to_numpy=True, show_progress_bar=True)
        np.save(work / f"{split}_question_embeddings.npy", vec.astype(np.float16))
    print("Embedding hoàn tất")


def block_topk(query, corpus_path, rows, dim, k, block=8192):
    device = "cuda"
    q = torch.from_numpy(query.astype(np.float32)).to(device)
    best_scores = torch.full((len(q), k), -1e9, device=device)
    best_idx = torch.full((len(q), k), -1, dtype=torch.long, device=device)
    corpus = np.memmap(corpus_path, dtype=np.float16, mode="r", shape=(rows, dim))
    for start in tqdm(range(0, rows, block), desc="Dense retrieval"):
        x = torch.from_numpy(np.asarray(corpus[start:start + block]).astype(np.float32)).to(device)
        scores = q @ x.T
        local_k = min(k, x.shape[0])
        s, idx = torch.topk(scores, local_k, dim=1)
        idx += start
        merged_s = torch.cat((best_scores, s), dim=1)
        merged_i = torch.cat((best_idx, idx), dim=1)
        best_scores, order = torch.topk(merged_s, k, dim=1)
        best_idx = torch.gather(merged_i, 1, order)
        del x, scores, s, idx, merged_s, merged_i, order
    return best_scores.cpu().numpy(), best_idx.cpu().numpy()


def fetch_contexts(path: Path, offsets, wanted):
    out = {}
    with path.open("rb") as f:
        for idx in sorted(set(int(x) for x in wanted)):
            f.seek(int(offsets[idx]))
            out[idx] = json.loads(f.readline())
    return out


def retrieve(args, cfg):
    data, work = args.data, args.work
    meta = json.loads((work / "context_embeddings.json").read_text())
    q = np.load(work / "public_question_embeddings.npy")
    scores, indices = block_topk(q, work / "context_embeddings.f16", meta["rows"], meta["dim"], cfg["retrieval_top_k"])
    offsets = np.load(work / "context_offsets.npy")
    lookup = fetch_contexts(data / "context_chunks.jsonl", offsets, indices.ravel())

    train = list(read_jsonl(data / "train_clean.jsonl"))
    tq = np.load(work / "train_question_embeddings.npy").astype(np.float32)
    q32 = q.astype(np.float32)
    example_scores = q32 @ tq.T
    example_idx = np.argpartition(example_scores, -2, axis=1)[:, -2:]
    public = list(read_jsonl(data / "public_clean.jsonl"))
    output = work / "retrieved.jsonl"
    with output.open("w", encoding="utf-8") as f:
        for n, question in enumerate(public):
            contexts_out = []
            for score, idx in zip(scores[n], indices[n]):
                row = dict(lookup[int(idx)])
                row["retrieval_score"] = float(score)
                contexts_out.append(row)
            ex_order = example_idx[n][np.argsort(example_scores[n, example_idx[n]])[::-1]]
            examples = [{"question": train[i]["question"], "answer": train[i]["answer"],
                         "score": float(example_scores[n, i])} for i in ex_order]
            record = {"id": question["id"], "question": question["question"],
                      "contexts": contexts_out, "examples": examples}
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(output)


def rerank(args, cfg):
    source, output = args.work / "retrieved.jsonl", args.work / "reranked.jsonl"
    finished = set()
    if output.exists():
        finished = {r["id"] for r in read_jsonl(output)}
    model = CrossEncoder(cfg["reranker_model"], device="cuda", trust_remote_code=True,
                         max_length=cfg["embedding_max_length"], automodel_args={"torch_dtype": torch.float16})
    with output.open("a", encoding="utf-8") as f:
        for row in tqdm(read_jsonl(source), total=count_lines(source), desc="Reranking"):
            if row["id"] in finished:
                continue
            pairs = [(row["question"], context_text(c)) for c in row["contexts"]]
            scores = model.predict(pairs, batch_size=cfg["reranker_batch_size"], show_progress_bar=False)
            order = np.argsort(scores)[::-1][:cfg["rerank_top_k"]]
            row["contexts"] = [dict(row["contexts"][i], rerank_score=float(scores[i])) for i in order]
            f.write(json.dumps(row, ensure_ascii=False) + "\n"); f.flush()
    print(output)


SYSTEM = """Bạn là trợ lý hỏi đáp pháp luật Việt Nam. Chỉ trả lời từ ngữ liệu được cung cấp.
Ưu tiên khớp nội dung với đáp án tham khảo gần nhất nhưng phải đối chiếu văn bản.
Viết thẳng câu trả lời, không mở đầu bằng 'Dựa trên các văn bản được cung cấp'.
Nêu căn cứ Điều/Khoản/Văn bản nếu có, sau đó kết luận rõ ràng. Không lặp ý, không bịa."""


def make_prompt(row):
    examples = "\n\n".join(f"Câu hỏi tương tự: {x['question']}\nĐáp án: {x['answer']}" for x in row["examples"])
    docs = "\n\n".join(
        f"[Văn bản {i+1}] {x.get('document_name','')} | {x.get('section','')}\n{x.get('text','')}"
        for i, x in enumerate(row["contexts"])
    )
    return f"""Ví dụ tham khảo:
{examples}

Ngữ liệu pháp luật:
{docs}

Câu hỏi: {row['question']}

Hãy trả lời chính xác, súc tích và đầy đủ ý pháp lý."""


def clean_answer(text):
    text = text.strip()
    text = re.sub(r"^(?:Trả lời|Đáp án)\s*:\s*", "", text, flags=re.I)
    text = re.sub(r"(?i)^Dựa trên (?:các )?văn bản (?:được )?cung cấp,?\s*", "", text)
    lines, seen = [], set()
    for line in text.splitlines():
        key = re.sub(r"\W+", " ", line.casefold()).strip()
        if key and key in seen:
            continue
        if key: seen.add(key)
        lines.append(line.rstrip())
    return "\n".join(lines).strip()


def generate(args, cfg):
    source, output = args.work / "reranked.jsonl", args.work / "generated_answers.jsonl"
    rows = list(read_jsonl(source))
    if args.max_questions:
        rows = rows[:args.max_questions]
    completed = {r["id"] for r in read_jsonl(output)} if output.exists() else set()
    tok = AutoTokenizer.from_pretrained(cfg["generator_model"], trust_remote_code=True)
    tok.padding_side = "left"
    if tok.pad_token_id is None: tok.pad_token_id = tok.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(
        cfg["generator_model"], torch_dtype=torch.bfloat16, device_map="auto",
        trust_remote_code=True, attn_implementation="sdpa")
    model.eval()
    pending = [r for r in rows if r["id"] not in completed]
    bs = cfg["generator_batch_size"]
    with output.open("a", encoding="utf-8") as f:
        for start in tqdm(range(0, len(pending), bs), desc="Generating"):
            batch = pending[start:start + bs]
            conversations = [[{"role": "system", "content": SYSTEM}, {"role": "user", "content": make_prompt(r)}] for r in batch]
            prompts = [tok.apply_chat_template(c, tokenize=False, add_generation_prompt=True) for c in conversations]
            inputs = tok(prompts, return_tensors="pt", padding=True, truncation=True,
                         max_length=cfg["generator_max_input_tokens"]).to(model.device)
            with torch.inference_mode():
                generated = model.generate(**inputs, max_new_tokens=cfg["generator_max_new_tokens"],
                    do_sample=False, repetition_penalty=1.08, no_repeat_ngram_size=8,
                    pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
            prompt_len = inputs["input_ids"].shape[1]
            answers = tok.batch_decode(generated[:, prompt_len:], skip_special_tokens=True)
            for row, answer in zip(batch, answers):
                f.write(json.dumps({"id": row["id"], "answer": clean_answer(answer)}, ensure_ascii=False) + "\n")
            f.flush()
    print(output)


def export(args, cfg):
    rows = list(read_jsonl(args.work / "generated_answers.jsonl"))
    result = {str(r["id"]): {"answer": r["answer"]} for r in rows}
    dump_json(args.output, result)
    print(f"Đã xuất {len(result)} đáp án: {args.output}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["embed", "retrieve", "rerank", "generate", "export"])
    p.add_argument("--data", type=Path, default=Path("/content/data/processed_legal_qa"))
    p.add_argument("--work", type=Path, default=Path("/content/legal_qa_work"))
    p.add_argument("--config", type=Path, default=Path(__file__).with_name("config.json"))
    p.add_argument("--output", type=Path, default=Path("/content/submission.json"))
    p.add_argument("--max-questions", type=int, default=0)
    a = p.parse_args(); a.work.mkdir(parents=True, exist_ok=True)
    cfg = load_cfg(a.config)
    globals()[a.stage](a, cfg)

if __name__ == "__main__":
    main()
