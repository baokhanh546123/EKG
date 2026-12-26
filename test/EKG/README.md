# ESKG Pipeline

Pipeline xây dựng **Encyclopedia Small Knowledge Graph** từ Wikipedia EN bằng PySpark và Spark NLP.
Code được tách từ notebook `Fix_KG_3_all_gpu_1_.ipynb` thành một gói Python có cấu trúc rõ ràng.

Luồng xử lý gồm 3 phase, giữ nguyên logic của notebook:

1. **Acquisition**: lấy mẫu Wikipedia, làm sạch markup, chạy NLP (NER, POS, dependency) trong worker riêng cho từng batch, gán kiểu thực thể, coreference, trích quan hệ.
2. **Refinement**: lọc theo độ tin cậy NER, hợp nhất thực thể, kiểm tra ontology, phát hiện xung đột, xuất CSV cho Gephi.
3. **Evolution**: theo dõi lịch sử tài liệu, thực thể, triple giữa các snapshot.

## Cấu trúc thư mục

```
eskg-pipeline/
├── pyproject.toml
├── Makefile
├── configs/                 cấu hình chạy (cpu, gpu, smoke) và ontology, fine type rules dạng JSON
├── data/                    raw/, interim/, processed/ (kết quả chạy mặc định ghi vào data/output*)
├── scripts/                 setup_colab.sh, setup_local.sh
├── src/eskg/
│   ├── cli.py               lệnh `eskg run` và `eskg analyze`
│   ├── model/               Config, hằng số (ontology, rule), schema Spark, trạng thái, ChangePlan
│   ├── tasks/               từng bước xử lý độc lập
│   │   ├── acquisition/       sampler, cleaner, nlp_batch
│   │   ├── entity/            typer
│   │   ├── coref/             rules (MinHash LSH + HAC), resolver (fastcoref hoặc rule)
│   │   ├── relation/          dependency (SDP), patterns, rebel, extractor, backend
│   │   ├── refinement/        confidence, entity_table, entity_resolver, validator, conflicts, pipeline
│   │   ├── evolution/         fingerprint, registry, store, tracker
│   │   ├── export/            graph_exporter (Gephi CSV)
│   │   └── analysis/          thống kê đồ thị, xuất GEXF, link prediction
│   ├── jobs/                ghép các task thành phase: acquisition, refinement, evolution, pipeline, analysis
│   ├── utils/               log, io, spark, monitor, text, progress
│   └── workers/nlp_worker.py  tiến trình Spark NLP chạy riêng cho mỗi batch
└── tests/                   unit/ và integration/ (có test end-to-end với worker NLP giả)
```

Quy ước: `tasks` không biết về `jobs`; `jobs` chỉ điều phối `tasks`; `model` và `utils` không phụ thuộc vào hai lớp trên.

## Cài đặt

Cần Java 17 trở lên.

```bash
bash scripts/setup_local.sh        # venv + pip install -e ".[dev]"
# hoặc trên Colab
bash scripts/setup_colab.sh
```

Backend coreference `fastcoref` (dùng khi có GPU) là extra: `pip install -e ".[coref]"`.

## Chạy

```bash
eskg run --config-file configs/smoke.json     # 200 tài liệu, backend dep + rule, chạy được trên CPU
eskg run --config-file configs/cpu.json
eskg run --config-file configs/gpu.json       # REBEL + fastcoref + embedding trên CUDA
eskg run --config-file configs/gpu.json --sample-size 20000 --run-phases 2,3
```

Mọi trường của `Config` đều có cờ CLI tương ứng (`--sample-size`, `--relation-backend`, ...), và cờ CLI ghi đè file cấu hình.
Gọi `eskg --sample-size 6000 ...` không có subcommand vẫn hiểu là `run`.

Sau khi chạy xong, phân tích kết quả Gephi:

```bash
eskg analyze --gephi-dir data/output_gpu/refined/gephi \
             --triples-dir data/output_gpu/refined/triples_refined \
             --gexf-path data/processed/graph.gexf
```

Lệnh này ghi `analysis_report.json` gồm thống kê nút cô lập, phân bố bậc, phân bố nhãn cạnh, phương pháp trích xuất, và MRR / Hits@K của Adamic-Adar, Resource Allocation, Preferential Attachment.

Dùng như thư viện:

```python
from eskg.model.config import Config
from eskg.jobs.pipeline import ESKGPipeline

ESKGPipeline(Config(sample_size=6000, output_dir="data/output")).run()
```

## Kiểm thử

```bash
make test        # unit test, không cần Spark
make test-all    # thêm test Spark local và test end-to-end (khoảng 3 phút)
make lint
```

Test end-to-end chạy đủ 3 phase bằng `tests/fixtures/fake_nlp_worker.py` thay cho Spark NLP, nên không cần tải model.

## Lưu ý khi chạy trên cluster

`start_spark` đang dùng `local[N]` như notebook. Các hàm chạy trong executor (coref rule, REBEL, dependency) được pickle theo tên module `eskg.*`,
vì vậy nếu chuyển sang master `spark://...` thì phải cài gói này (`pip install .`) trên mọi worker hoặc truyền `--py-files`.

## Thay đổi so với notebook

Sửa lỗi:

- `extract_dependency_triples`: chủ thể và đối tượng được gán theo thứ tự mention trong danh sách, mà thứ tự này đến từ `collect_list` của Spark nên không ổn định.
  Khi thứ tự bị đảo, kiểm tra domain/range loại mất triple (test end-to-end ban đầu chỉ giữ được 3 trên 6 triple). Nay mention được sắp theo vị trí token. Ảnh hưởng backend `dep` (CPU), không ảnh hưởng REBEL.
- `Config.nlp_worker_cores` khai báo kiểu `"str"` nhưng mặc định là `2`; nay là `int`.
- Thông báo lỗi của `relation_backend` thiếu `dep`.

Dọn dẹp, không đổi hành vi:

- Bỏ code không được gọi ở đâu: `normalize_wikipedia_record`, `parse_rebel_output`, `run_relation_chunks`, `relation_fingerprint`, `RELATION_ARROW_SCHEMA`, biến `effective_partitions`, biến `window`.
- `SchemaValidator.validate` còn khối tính `domain_fine_err` bị ghi đè ngay sau đó; đã xóa khối thừa.
- Tham chiếu `openie` còn sót trong `_relation_predictions`; `except:` trần trong `start_spark` đổi thành `except Exception:`.
- `ESKGPipeline` (một lớp lớn) tách thành `PipelineContext` giữ trạng thái chung và ba job `AcquisitionJob`, `RefinementJob`, `EvolutionJob`.
- Các cell riêng của Colab (apt, pip, mount Drive, zip) chuyển sang `scripts/setup_colab.sh`; các cell phân tích sau khi chạy chuyển thành `eskg analyze`.
- `output_dir` mặc định đổi từ `eskg_output` thành `data/output`.

## Ánh xạ từ notebook

| Cell notebook | Vị trí mới |
|---|---|
| 7-8, 12 (tiện ích) | `utils/`, `model/status.py` |
| 10, 12 (Config) | `model/constants.py`, `model/config.py` |
| 14-16 | `utils/spark.py` |
| 19 | `tasks/acquisition/sampler.py` |
| 21-22 | `tasks/acquisition/cleaner.py`, `nlp_batch.py` |
| 24-25 | `tasks/entity/typer.py` |
| 27-28 | `tasks/coref/` |
| 30-32 | `tasks/relation/` |
| 34-44 | `tasks/refinement/` |
| 45 | `tasks/export/graph_exporter.py` |
| 47 | `tasks/evolution/` |
| 49 | `jobs/` |
| 50-52 | `cli.py`, `configs/*.json` |
| 55-67 | `tasks/analysis/`, `jobs/analysis.py` |
