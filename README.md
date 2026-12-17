# Mini scikit-learn

Đồ án cuối kỳ môn **Phương pháp lập trình hướng đối tượng (Python)**, HK1 2026–2027, đề tài 6.

Đây là một thư viện học máy cổ điển có giao diện thống nhất `fit` / `predict` / `transform` theo phong cách scikit-learn. Phần lõi chỉ dùng thư viện chuẩn và `numpy` (`matplotlib` dùng để vẽ). `scikit-learn` chỉ xuất hiện trong test và báo cáo để so sánh kết quả.

## Thành viên

| Mảng | Phạm vi | Họ tên | MSSV | GitHub |
|---|---|---|---|---|
| **A** | Lõi estimator và mô hình | | | |
| **B** | Tiền xử lý, Pipeline, cây quyết định, lưu trữ | | | |
| **C** | Đánh giá, chọn mô hình, hạ tầng dự án | | | |

---

## Cài đặt và chạy

> Mảng C cần cấu hình xong `pyproject.toml` (Mốc 1) thì các lệnh dưới đây mới chạy được.

```powershell
# 1. Tạo môi trường ảo (Python >= 3.12)
python -m venv .venv
.venv\Scripts\activate            # Windows
# source .venv/bin/activate       # macOS / Linux

# 2. Cài package ở chế độ editable, kèm công cụ dev
pip install -e ".[dev]"

# 3. Kiểm tra chất lượng (3 lệnh này cũng là nội dung của KiemTra.txt)
ruff check .
mypy --strict src
pytest --cov=src --cov-report=term-missing

# 4. Chạy demo
python -m mini_sklearn
```

---

## Cây thư mục

Ký hiệu **[A] / [B] / [C]** cho biết mảng chịu trách nhiệm chính về file đó. Mỗi file `.py` có sẵn một dòng chú thích ở đầu, ghi người phụ trách và những gì cần viết trong file.

```text
Mini_Scikit_Learn/
├── pyproject.toml                  [C] tên, phiên bản, dependency; cấu hình Ruff, mypy, pytest, coverage
├── README.md                       [C] file này
├── .gitignore                      bỏ qua .venv, __pycache__, cache của công cụ
│
├── src/mini_sklearn/               ── MÃ NGUỒN (package chính) ──
│   ├── __init__.py                 [C] xuất API công khai
│   ├── __main__.py                 [C] CLI demo: python -m mini_sklearn
│   ├── exceptions.py               [C] cây exception            ★ HỢP ĐỒNG
│   │
│   ├── protocols.py                [A] Protocol Estimator, Predictor, Transformer   ★ HỢP ĐỒNG
│   ├── base.py                     [A] BaseEstimator (ABC), BaseClassifier, BaseRegressor   ◆ NỀN MÓNG
│   ├── mixins.py                   [A] ReprMixin, ClassifierMixin, TransformerMixin         ◆ NỀN MÓNG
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
│   ├── conftest.py                 [C] fixture DỮ LIỆU dùng chung, seed cố định   ★ HỢP ĐỒNG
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

---

## Ý nghĩa từng phần

### 1. Thư mục gốc

| File | Ý nghĩa |
|---|---|
| `pyproject.toml` | "Chứng minh thư" của dự án. Khai báo tên package, phiên bản Python (≥ 3.12) và dependency (`numpy`, `matplotlib`). Nhóm `dev` chứa `ruff`, `mypy`, `pytest`, `pytest-cov`, `scikit-learn`. File này cũng chứa cấu hình cho Ruff, mypy (strict), pytest và coverage. Đây là bằng chứng cho **checklist 01**. |
| `README.md` | Hướng dẫn cài đặt, cách chạy, lệnh demo và danh sách thành viên. Đề bắt buộc có ở cả 2 mốc. |
| `.gitignore` | Không đưa `.venv`, `__pycache__`, cache và `.env` lên Git, vì đề cấm nộp những thứ này. |

### 2. `src/mini_sklearn/`: mã nguồn

Đặt mã trong `src/` (thay vì để package ngay ở gốc) để test luôn chạy trên **package đã cài**, không phải trên file nằm cạnh. Nhờ vậy, nếu quên khai báo gì trong `pyproject.toml` thì lỗi sẽ lộ ra ngay. `mini_sklearn` là tên dùng khi import:

```python
from mini_sklearn.models.knn import ...
from mini_sklearn.pipeline import Pipeline
```

Mã chia thành **4 tầng**. Tầng dưới không được import tầng trên:

```text
 Tầng 0  exceptions.py                          ← không phụ thuộc ai
 Tầng 1  base.py, protocols.py, mixins.py       ← "hợp đồng" chung của mọi estimator
 Tầng 2  models/, preprocessing/, pipeline.py   ← các estimator cụ thể
 Tầng 3  clone.py, metrics.py, model_selection/,
         persistence.py, datasets.py            ← công cụ làm việc VỚI estimator
 Đỉnh    __main__.py                            ← ghép mọi thứ lại để demo
```

Quy tắc này giữ cho thiết kế đúng **Dependency Inversion**. Ví dụ, `GridSearchCV` chỉ biết `BaseEstimator`/`Protocol` chứ không biết `KNN` cụ thể. Bạn có thể dẫn chứng điểm này trong mục SOLID của báo cáo.

#### Tầng 0: `exceptions.py` [C]
Cây exception riêng: `MiniSklearnError` → `NotFittedError`, `InvalidParameterError`, `ShapeMismatchError` (checklist 10). File này **phải xong đầu tiên**, vì A và B đều `raise` các lỗi này.

#### Tầng 1: lõi estimator [A]
| File | Ý nghĩa |
|---|---|
| `base.py` | `BaseEstimator` là ABC, có `get_params`/`set_params` dùng chung. `fit()` kiểm tra đầu vào rồi gọi `_fit()` trừu tượng (**Template Method**). Cây kế thừa `BaseEstimator → BaseClassifier / BaseRegressor → mô hình cụ thể` (checklist 07, 08). |
| `protocols.py` | `Estimator` (`fit`, `get_params`, `set_params`), `Predictor` (thêm `predict`), `Transformer` (thêm `transform`) dạng `typing.Protocol`. Pipeline, persistence, clone, cross-validation và grid search **chỉ dựa vào các Protocol này**, nên B và C không phải chờ mô hình thật của A (checklist 08). |
| `mixins.py` | `ReprMixin`, `ClassifierMixin` (`score`), `TransformerMixin` (`fit_transform`). Mỗi mixin phải được dùng cho **≥ 2 lớp** (checklist 09). |

> ⚠️ **Hợp đồng chung được chốt đầu tiên** (`exceptions.py`, `protocols.py`, fixture dữ liệu, `pyproject.toml`), sau đó đến **nền móng** (`base.py`, `mixins.py`). Xem mục [Làm việc độc lập](#làm-việc-độc-lập).

#### Tầng 2: các estimator cụ thể
| Vị trí | Mảng | Ý nghĩa |
|---|---|---|
| `models/` | A | Mỗi mô hình một file. `distances.py` tách riêng các hàm khoảng cách để kNN nhận qua `metric=`, nên có thể đổi cách tính mà không sửa lớp kNN (**Strategy**). |
| `models/tree/` | B | Cây quyết định gồm nhiều lớp nên được gom vào một thư mục con. `criteria.py` chứa gini/entropy hoán đổi được, `node.py` chứa cấu trúc nút. *Phương án dự phòng:* đổi thành `models/naive_bayes.py`. |
| `preprocessing/` | B | `BaseScaler` là lớp cha của `StandardScaler` và `MinMaxScaler`; `LabelEncoder` mã hóa nhãn. Thuộc tính `mean_`, `scale_` chỉ đọc (checklist 02). `classes_` trả bản sao phòng thủ (checklist 04). |
| `pipeline.py` | B | `Pipeline` chứa các estimator khác và được dùng như **một** mô hình (**Composite**). |

#### Tầng 3: công cụ làm việc với estimator
| Vị trí | Mảng | Ý nghĩa |
|---|---|---|
| `clone.py` | C | Tạo bản sao chưa huấn luyện từ `get_params()` (**Prototype**). Cross-validation và grid search cần bản sao "sạch" cho mỗi fold, mỗi bộ tham số. |
| `metrics.py` | C | Các hàm chấm điểm và `ConfusionMatrix` (có `__add__` để cộng dồn qua các fold, checklist 06). |
| `model_selection/` | C | `split.py` chứa `train_test_split` và `KFold` (`split()` là generator). `param_grid.py` chứa `ParamGrid`, một container. `validation.py` chứa `cross_val_score` (tham số `scoring=` là callback, checklist 01) và `CVResult`. `grid_search.py` chứa `GridSearchCV`. |
| `persistence.py` | B | Lưu và tải mô hình ra JSON: estimator ↔ dict qua `get_params()` và các thuộc tính có hậu tố `_`. Thuộc tính lớp `_registry` ánh xạ tên lớp sang lớp, **dựng từ cây lớp con của `BaseEstimator`**, nên các mô hình không cần import `persistence` để tự đăng ký. `from_dict` là `@classmethod` (**Factory/Registry**, checklist 04). |
| `datasets.py` | C | Đọc CSV trong `data/` qua context manager tự viết (checklist 10). |

#### Đỉnh: `__main__.py` [C]
Cho phép chạy `python -m mini_sklearn`. Đây là kịch bản demo: tải Iris, dựng Pipeline, chạy grid search, lưu rồi tải lại mô hình, in kết quả. Có `if __name__ == "__main__":`.

### 3. `tests/`: kiểm thử

- **Cấu trúc giống `src/`**: muốn tìm test của `src/mini_sklearn/models/knn.py` thì mở `tests/models/test_knn.py`. Người viết module nào thì viết test cho module đó.
- `conftest.py` [C] chỉ chứa **fixture dữ liệu** dùng chung (Iris, dữ liệu hồi quy, seed cố định). Đây là một phần của hợp đồng chung.
- **Lớp giả (fake) mỗi người tự viết trong file test của mình**: `FakeEstimator` trong test grid search (C), transformer giả trong test Pipeline (B)... Nhờ vậy test của ai chỉ cần mã của người đó, hợp đồng và nền móng (checklist 11: fixture, fake).
- `test_integration.py` [C] là **nơi duy nhất** test mã của cả 3 mảng chạy cùng nhau, viết ở bước tích hợp.
- `comparison/` chứa các test so sánh với scikit-learn thật. Mỗi file nên bắt đầu bằng `pytest.importorskip("sklearn")` để máy không cài sklearn vẫn chạy được phần test còn lại.
- **Tái lập được**: mọi chỗ có ngẫu nhiên (KMeans, split, KFold) đều nhận `random_state`, và test không được cần mạng.
- Ngoài fixture, nhớ dùng đủ `@pytest.mark.parametrize` và `pytest.raises`. Mục tiêu coverage **≥ 70%**.

### 4. `data/`: dữ liệu mẫu [C]
Dữ liệu CSV nhỏ để test và demo chạy offline. Dự kiến có:
- `iris.csv`: 150 dòng, 4 đặc trưng và cột nhãn.
- `regression_small.csv`: một bộ hồi quy nhỏ (vài trăm dòng trở xuống).

Không đưa dữ liệu lớn lên Git.

### 5. `docs/`: tài liệu nộp
| Vị trí | Nội dung | Mốc |
|---|---|---|
| `DeXuat.pdf` | File đề xuất 2–3 trang | 1 |
| `class_diagram/` | `ClassDiagram.drawio` (hoặc `.puml`/`.mdj`) và `ClassDiagram.png`. Phải thể hiện association, aggregation, composition, dependency, generalization, realization, kèm bội số | 1 (nháp), 2 (cuối) |
| `report/` | `BaoCao.pdf` (≤ 20 trang), `Checklist.pdf` (12 dòng, đã điền vị trí trong mã), `Slides.pdf` | 2 |
| `submission/` | `KiemTra.txt` (output nguyên văn của `ruff check .`, `mypy --strict src`, `pytest ...`), `Repo.txt` (link repo và tên tag) | 1, 2 |

---

## Làm việc độc lập

Một thư viện có kế thừa thì không tách rời hoàn toàn được, nên nhóm **gom mọi phụ thuộc chéo vào đầu đồ án**. Sau đó, mỗi người chỉ phụ thuộc vào giao diện, không phụ thuộc vào mã cài đặt của người khác. Chi tiết xem mục 3.1 của [docs/DeXuat.pdf](docs/DeXuat.pdf).

1. **★ Hợp đồng chung, chốt đầu tiên:** `exceptions.py` (C), `protocols.py` (A), fixture dữ liệu trong `tests/conftest.py` (C), `pyproject.toml` (C). Sau khi chốt thì **đóng băng**: muốn sửa phải mở PR riêng (tiêu đề bắt đầu bằng `contract:`) và được **cả 3 người duyệt**.
2. **◆ Nền móng, merge ngay sau hợp đồng:** `base.py`, `mixins.py` (A). Đây là phần duy nhất người khác kế thừa trực tiếp. Trong lúc A làm nền móng, B và C chỉ làm phần không cần đến nó.
3. **Phụ thuộc vào giao diện, không vào lớp cụ thể:** Pipeline, persistence, clone, cross-validation, grid search chỉ gọi phương thức trong Protocol. **Không import mô hình cụ thể của người khác** (trừ `__main__.py` và `test_integration.py`).
4. **Test độc lập:** test của mỗi người chỉ dùng mã của mình, hợp đồng, nền móng và lớp giả tự viết.
5. **Mỗi file một chủ** (ghi ở dòng đầu file): chỉ chủ file được sửa, nên không xảy ra xung đột khi merge. Cần đổi file của người khác thì mở issue cho chủ file.

### Kế hoạch theo giai đoạn (3 cột chạy song song)

| Giai đoạn | A | B | C |
|---|---|---|---|
| **Hợp đồng chung** ★ | `protocols.py` | Cập nhật đề xuất, khung class diagram | Repo, `pyproject.toml`, `exceptions.py`, `conftest.py`, `data/` |
| **Nền móng** ◆ | `base.py`, `mixins.py`, test → merge | `tree/criteria.py`, `tree/node.py`, test | `metrics.py`, test |
| **Phát triển Mốc 1** | LinearRegression, kNN, `distances.py`, test | BaseScaler, StandardScaler, MinMaxScaler, LabelEncoder, test | `datasets.py` + context manager, `train_test_split`, test |
| **Nộp Mốc 1** | Ruff, mypy sạch phần mình | Class diagram nháp | `KiemTra.txt`, tag `moc1` |
| **Phát triển Mốc 2** | KMeans, hoàn thiện mixin, so sánh scikit-learn, tổng hợp báo cáo mục 7 | Pipeline, cây quyết định, persistence | KFold, `clone`, `cross_val_score`, `ParamGrid`, `GridSearchCV`, CLI demo |
| **Tích hợp** | Tích hợp (C chủ trì): `test_integration.py`, coverage ≥ 70%, class diagram cuối (B), báo cáo | | |
| **Nộp Mốc 2** | Slide, demo, `KiemTra.txt`, `Checklist.pdf`, tag `moc2` | | |

Chỉ có **3 thời điểm cả nhóm cần làm cùng nhau**: chốt hợp đồng, merge nền móng và tích hợp.

## Quy ước Git

- **Mỗi người commit bằng tài khoản của mình**, commit đều đặn. Repo chỉ có vài commit lớn sát hạn sẽ bị xem xét khi chấm điểm cá nhân.
- Không push thẳng vào `main`. Mỗi việc làm trên một nhánh riêng, đặt tên theo mảng, ví dụ `a/base-estimator`, `b/scalers`, `c/metrics`.
- **Review chéo qua pull request** theo vòng **A → B → C → A**: PR của A do B duyệt, PR của B do C duyệt, PR của C do A duyệt.
- **Chỉ sửa file mình sở hữu.** PR sửa hợp đồng chung phải có tiêu đề bắt đầu bằng `contract:` và được cả 3 người duyệt.
- Trước khi mở PR, phải chạy cả 3 lệnh `ruff check .`, `mypy --strict src`, `pytest` và không có lỗi.
- Commit message ngắn gọn, ví dụ `feat(knn): thêm tham số metric`, `test(metrics): parametrize precision/recall`.
- Gắn tag `moc1` / `moc2` vào đúng commit được chấm: `git tag moc1 && git push origin moc1`.

## Liêm chính học thuật và AI

- Mã và class diagram do nhóm tự thiết kế và viết. Mã tham khảo từ nguồn ngoài phải ghi nguồn bằng comment ngay trong mã và ghi lại trong báo cáo.
- Mỗi người tự khai việc dùng công cụ AI trong báo cáo (mục 8).
- Khi vấn đáp, mỗi người phải giải thích được **từng dòng** trong phần mình phụ trách và nắm khái niệm của đủ 12 dòng checklist.
