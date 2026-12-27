# Mini scikit-learn

Đồ án cuối kỳ môn **Phương pháp lập trình hướng đối tượng (Python)**, HK1 2026–2027, đề tài 6.

Đây là một thư viện học máy cổ điển có giao diện thống nhất `fit` / `predict` / `transform` theo phong cách scikit-learn. Phần lõi chỉ dùng thư viện chuẩn và `numpy` (`matplotlib` dùng để vẽ). `scikit-learn` chỉ xuất hiện trong test và báo cáo để so sánh kết quả.

## Thành viên

| Mảng | Phạm vi | Họ tên | MSSV |
|---|---|---|---|
| **A** | Lõi estimator và mô hình | Phạm Văn Thắng | 25122055 |
| **B** | Tiền xử lý, Pipeline, cây quyết định, lưu trữ | Đào Việt Hùng | 25122068 |
| **C** | Đánh giá, chọn mô hình, hạ tầng dự án | Trương Tiến Dương | 25122064 |

---

## Cài đặt và chạy

### Yêu cầu
- Python >= 3.12

### Cài đặt (Windows CMD)
```cmd
python -m venv .venv
.venv\Scripts\activate.bat
pip install -e ".[dev]"
```

### Kiểm tra mã nguồn và chạy test
```cmd
ruff check .
mypy --strict src
pytest
```

## Cây thư mục

```text
Mini_Scikit_Learn/
├── pyproject.toml                  [C] tên, phiên bản, dependency; cấu hình Ruff, mypy, pytest, coverage
├── README.md                       [C] file này
├── .gitignore                      bỏ qua .venv, __pycache__, cache của công cụ
│
├── src/mini_sklearn/               ── MÃ NGUỒN (package chính) ──
│   ├── __init__.py                 [C] xuất API công khai
│   ├── __main__.py                 [C] CLI demo: python -m mini_sklearn
│   ├── exceptions.py               [C] cây exception
│   │
│   ├── protocols.py                [A] Protocol Estimator, Predictor, Transformer
│   ├── base.py                     [A] BaseEstimator (ABC), BaseClassifier, BaseRegressor
│   ├── mixins.py                   [A] ReprMixin, ClassifierMixin, TransformerMixin
│   ├── clone.py                    [C] clone(): bản sao chưa huấn luyện (Prototype)
│   │
│   ├── models/                     ── CÁC MÔ HÌNH ──
│   │   ├── linear_regression.py    [A] LinearRegression
│   │   ├── knn.py                  [A] kNN, tham số metric=
│   │   ├── distances.py            [A] các hàm khoảng cách (Strategy)
│   │   ├── kmeans.py               [A] KMeans
│   │   └── tree/                   [B] cây quyết định
│   │       ├── decision_tree.py        DecisionTreeClassifier
│   │       ├── criteria.py             gini / entropy hoán đổi được
│   │       └── node.py                 nút của cây
│   │
│   ├── preprocessing/              ── TIỀN XỬ LÝ ── [B]
│   │   ├── base_scaler.py          BaseScaler (lớp cha chung)
│   │   ├── standard_scaler.py      StandardScaler
│   │   ├── minmax_scaler.py        MinMaxScaler
│   │   └── label_encoder.py        LabelEncoder
│   ├── pipeline.py                 [B] Pipeline (Composite)
│   ├── persistence.py              [B] lưu/tải JSON + registry (Factory/Registry)
│   │
│   ├── datasets.py                 [C] đọc Iris và bộ hồi quy từ data/
│   ├── metrics.py                  [C] accuracy, precision, recall, mse, ConfusionMatrix
│   └── model_selection/            ── ĐÁNH GIÁ VÀ CHỌN MÔ HÌNH ── [C]
│       ├── split.py                train_test_split, KFold
│       ├── param_grid.py           ParamGrid (container)
│       ├── validation.py           cross_val_score, CVResult
│       └── grid_search.py          GridSearchCV
│
├── tests/                          ── KIỂM THỬ (pytest), cấu trúc giống src/ ──
│   ├── conftest.py                 [C] fixture DỮ LIỆU dùng chung, seed cố định
│   ├── test_exceptions.py          [C]
│   ├── test_base.py                [A]
│   ├── test_mixins.py              [A]
│   ├── test_pipeline.py            [B]
│   ├── test_persistence.py         [B]
│   ├── test_datasets.py            [C]
│   ├── test_metrics.py             [C]
│   ├── test_integration.py         [C] test end-to-end, nơi duy nhất dùng mã cả 3 mảng
│   ├── models/                     [A] linear_regression, knn, kmeans · [B] decision_tree
│   ├── preprocessing/              [B] scalers, label_encoder
│   ├── model_selection/            [C] split, validation, grid_search
│   └── comparison/                 so sánh với scikit-learn thật, mỗi người một file
│       ├── test_compare_models.py              [A]
│       ├── test_compare_preprocessing_tree.py  [B]
│       └── test_compare_metrics_selection.py   [C]
│
├── data/                           [C] dữ liệu mẫu nhỏ (CSV)
│
└── docs/                           ── TÀI LIỆU NỘP ──
    ├── DeXuat.pdf                  [B] file đề xuất (Mốc 1)
    ├── de_xuat/DeXuat.tex          [B] mã nguồn LaTeX của đề xuất (sửa file này rồi biên dịch lại)
    ├── class_diagram/              [B ghép, mỗi người vẽ phần mình] ClassDiagram.drawio + .png
    ├── report/                     BaoCao.pdf, Checklist.pdf, Slides.pdf (Mốc 2)
    └── submission/                 [C] KiemTra.txt, Repo.txt cho từng mốc
```

## Liêm chính học thuật và AI

- Mã và class diagram do nhóm tự thiết kế và viết. Mã tham khảo từ nguồn ngoài phải ghi nguồn bằng comment ngay trong mã và ghi lại trong báo cáo.
- Mỗi người tự khai việc dùng công cụ AI trong báo cáo (mục 8).
- Khi vấn đáp, mỗi người phải giải thích được **từng dòng** trong phần mình phụ trách và nắm khái niệm của đủ 12 dòng checklist.
