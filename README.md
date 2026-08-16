# Legal QA pipeline — Colab A100

Pipeline dùng duy nhất các model nằm trong danh sách DSC@UIT 2026:

- Embedding: `BAAI/bge-m3`
- Reranker: `BAAI/bge-reranker-v2-m3`
- Generator: `Qwen/Qwen3-4B-Instruct-2507`

## Chạy trên Colab

1. Chọn A100 và High-RAM.
2. Mount Drive và clone repository.
3. Cài `requirements.txt`.
4. Chạy `prepare_data.py` để chỉ giải nén bản dữ liệu mới.
5. Chạy lần lượt `embed`, `retrieve`, `rerank`, `generate`, `export`.

Các bước `embed`, `rerank`, `generate` đều có khả năng tiếp tục từ kết quả đang có.
Để thử nhanh generation, thêm `--max-questions 10`.

Chi tiết và các cell đã chuẩn bị sẵn nằm trong `run_colab_a100.ipynb`.

