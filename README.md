# Lab ETA V3.2: kiểm thử, CI và rollback model

Bộ mã minh họa cho **Advanced DevOps**, dùng ở slide 63, 65 và 70. Toàn bộ dữ liệu là giả lập. ETA (*Estimated Time of Arrival*) trong lab là **số phút giao dự báo**, không phải thời gian phản hồi API. Nhánh này dùng hồi quy tuyến tính Bayesian để dự báo ETA và độ bất định. Lab không tái tạo mô hình DeepETA của Uber, không triển khai dịch vụ giao hàng và không dùng tài khoản MLflow cloud.

**Ba việc khác nhau:** test kiểm cách chuyển đổi dữ liệu; quality gate kiểm chất lượng dự báo; Model Registry quản lý phiên bản và giúp quay về bản ổn định. **Lộ trình giảng:** Slide 63 (8 phút): chạy test **xanh → đỏ → xanh**, mục 2. Slide 65: nếu chiếu live phần registry, chuẩn bị trước mục 5. Slide 70: giao mục 3 và 5, dùng mục 4 nếu muốn sinh viên xem CI trên một pull request thật. Các bước cục bộ được kiểm thử trên Mac với Python **3.12.3**; GitHub Actions dùng Python **3.11** và được mô phỏng cục bộ, chưa xác minh bằng PR thật.

## 1. Chuẩn bị trên Mac

Mở Terminal. Khối lệnh này sao chép bộ lab đã giải nén trên Google Drive sang thư mục tạm. Mọi sửa đổi cố ý, môi trường Python và cơ sở dữ liệu MLflow sẽ nằm ở bản tạm, không đồng bộ lên Drive. Nếu anh đặt lab nơi khác, chỉ cần sửa giá trị `LAB`.

```bash
LAB="$HOME/Library/CloudStorage/GoogleDrive-truongphuoc.hung@gmail.com/My Drive/01_WORKING/02_HCMUS/01_Teaching/01_Undergrade/Advanced DevOps/Lecture - 2026/Advanced_DevOps_ETA_Lab_V3.2"
DEMO="$(mktemp -d "${TMPDIR:-/tmp}/eta-demo.XXXXXX")"
cp -R "$LAB/." "$DEMO/" && cd "$DEMO" &&
  python3.12 -m venv .venv && source .venv/bin/activate &&
  python -m pip install -r requirements.txt
```

- Có thể dùng Python 3.11 hoặc 3.12. Trên máy khác, mở Terminal trong **bản sao** của thư mục chứa `train.py` và dùng ba lệnh từ `python3.12 -m venv .venv` trở đi. Windows PowerShell: tạo bằng `py -3.12 -m venv .venv`, kích hoạt bằng `.\.venv\Scripts\Activate.ps1` hoặc gọi `.\.venv\Scripts\python.exe` thay cho `python`.
- Cài thư viện trước giờ lên lớp khi còn mạng. Nếu định chiếu registry, cài thêm ngay bằng `python -m pip install -r requirements-registry.txt`; lần kiểm thử trên Mac (MLflow 3.18.0) mất khoảng 2 phút. GitHub Actions thật cần mạng. Sau khi cài, test, train, quality gate và registry đều có thể chạy cục bộ.
- Giữ Terminal này trong suốt demo. Nếu mở cửa sổ mới, vào đúng thư mục demo rồi chạy lại `source .venv/bin/activate`. Có thể ghi lại đường dẫn bằng `pwd`.

## 2. Demo slide 63: xanh → đỏ → xanh

### Xanh: kiểm dự án đang khỏe

```bash
python -m pytest -q
```

Kỳ vọng **`8 passed`**. Bộ test kiểm chuyển đổi mét → km, giữ nguyên giá trị km, dải khoảng cách của dữ liệu, từ chối giá trị không hợp lệ, chia tập đúng thời gian và độ bất định của mô hình Bayesian.

### Đỏ: mô phỏng bỏ quên phép chia

Trên **bản tạm**, mở `features.py` (trên Mac có thể dùng `open -t features.py`). Trong nhánh `if unit == "m":`, sửa đúng một dòng:

```diff
-        return value / 1000
+        return value
```

Lưu và chạy riêng test đổi mét sang km để sinh viên dễ đọc lỗi:

```bash
python -m pytest -q -k met_sang_km
```

Kỳ vọng **`1 failed, 7 deselected`**; test muốn `2.5`, thực tế nhận `2500`. Nếu chạy cả suite ở trạng thái đỏ, ít nhất test đổi đơn vị và test kiểm dải khoảng cách sẽ phát hiện lỗi. Đây là lỗi ta **cố ý tạo**, không phải lỗi cài đặt. Một API vẫn có thể trả HTTP 200 khi đơn vị sai như vậy.

### Xanh lại: sửa nguyên nhân, giữ test

Đổi lại thành `return value / 1000`, lưu, rồi chạy lại toàn bộ:

```bash
python -m pytest -q
```

Kỳ vọng **`8 passed`**. Khi giảng: khoảng 2 phút xanh, 3 phút đọc lỗi đỏ, 3 phút sửa và chốt. Nếu không chạy live được, chiếu `DEMO_OFFLINE.txt`; đây là log minh họa cục bộ, không phải log GitHub.

## 3. Dữ liệu, huấn luyện và cổng chất lượng

`data/eta_orders.csv` đã có sẵn, gồm **320 đơn giả lập**. `ordered_at` dùng để xếp thứ tự; `distance` và `unit` được chuẩn hóa thành `distance_km`; `peak` cho biết giờ cao điểm tại thời điểm đặt; `actual_minutes` là số phút giao thật, chỉ dùng làm nhãn. Chia theo thời gian: **240 đơn đầu để train, 80 đơn sau để đánh giá**. Không trộn ngẫu nhiên dữ liệu tương lai vào tập train.

```bash
python train.py --smoke
python train.py
python gate.py --baseline champion
```

| Lệnh | Kiểm gì? | Kết quả kỳ vọng với CSV gốc |
|---|---|---|
| `train.py --smoke` | Pipeline chạy được với 200 dòng train đầu; MAE hữu hạn | `SMOKE OK \| train=200, validation=80` |
| `train.py` | Fit hai mô hình trên đủ tập train | `TRAIN OK \| train=240, validation=80` |
| `gate.py --baseline champion` | So MAE trên cùng 80 đơn và riêng nhóm đơn xa | `GATE PASSED (offline)` |

**Hai mô hình:** cả baseline/champion và challenger đều dùng hồi quy tuyến tính Bayesian. Baseline fit một đường theo khoảng cách; challenger fit hai đường riêng cho giờ cao điểm và giờ thường. Mô hình giả định nhiễu Gaussian với độ lệch chuẩn 3 phút, prior Gaussian cho intercept và slope; `train.py` tính posterior và in khoảng dự báo xấp xỉ 95% cho một đơn mẫu. `±` thể hiện bất định dự báo theo giả định này, không phải bảo đảm về độ phủ ngoài thực tế. **MAE** là trung bình độ lệch tuyệt đối (phút), càng thấp càng tốt. Với CSV gốc, gate cho MAE toàn tập khoảng **2,732 → 1,971** và nhóm đơn xa **2,467 → 1,935** (39 đơn xa). Điều kiện: challenger không kém về MAE tổng, và MAE nhóm **> 5 km** không vượt baseline quá **1 phút**. Không có đơn xa hoặc không đạt điều kiện thì gate trả lỗi.

**Vì sao không thay test bằng gate?** Khi bỏ phép chia mét → km, cả baseline và challenger có thể học và được đánh giá trên cùng đặc trưng sai. Gate vẫn có thể báo đạt dù dữ liệu đầu vào sai; nhóm đơn xa có thể bị đếm sai. Test đổi đơn vị và test dải khoảng cách mới bắt lỗi này. Khôi phục `/ 1000` và kiểm lại `8 passed` trước khi so MAE với bảng trên.

Trong lệnh gate, `champion` là **baseline được fit lại trong lab**, không phải truy vấn MLflow. Gate chỉ đánh giá offline, không tự đổi alias hay deploy. Số liệu canary trong bài tập slide 67 là ví dụ khác.

Nếu muốn tái tạo CSV gốc trên **bản tạm**, chạy `python generate_data.py`. Lệnh ghi đè `data/eta_orders.csv` bằng 320 dòng với seed cố định; không cần tải bộ dữ liệu ngoài.

## 4. Tùy chọn: chạy CI bằng GitHub Actions

**Diễn tập không cần GitHub:** trong môi trường đã cài ở mục 1, chạy chuỗi lệnh theo thứ tự của job (không thay cho kết quả trên runner):

```bash
python -m pytest -q &&
  python train.py --smoke &&
  python gate.py --baseline champion
```

Ở trạng thái đỏ, dấu `&&` dừng chuỗi ngay sau test lỗi; ở trạng thái xanh, cả ba bước chạy hết. Nếu muốn chiếu một PR thật, dùng **repo do anh quản lý và được phép dùng**. Đưa nội dung lab vào repo, bao gồm thư mục ẩn `.github/` và `.gitignore`; trên Finder có thể bấm **Cmd + Shift + .** để thấy file ẩn. Không đưa `.venv/`, `.eta_mlflow/` hay cache vào Git.

1. Tạo một nhánh demo, cố ý bỏ phép chia như mục 2. Mở pull request vào nhánh đích trong repo demo, rồi xem tab **Checks**. Workflow `ml-ci` chạy job `test`: cài pytest, chạy test, smoke train rồi quality gate. Khi pytest lỗi, các bước sau bị bỏ qua.
2. Đẩy bản sửa vào **chính nhánh PR đó** và xem job chạy lại. Chuẩn bị PR/log trước buổi dạy để không phải đợi runner.
3. **CI đỏ không tự chặn merge.** Muốn chặn, cấu hình nhánh đích yêu cầu status check đạt và chọn đúng check của job. Không cần merge PR để chứng minh demo. Xem [GitHub Docs: protected branches](https://docs.github.com/en/repositories/configuring-branches-and-merges-in-your-repository/managing-protected-branches/about-protected-branches).

## 5. Slide 65: `registry_demo.py` làm gì?

**Model Registry** giống danh mục phiên bản có thể truy vết: tên model ổn định, nhiều version, và alias có thể trỏ sang version khác. Script mô phỏng thao tác **đăng ký → chọn bản mới → quay về bản cũ → nạp lại**. Không cần mở server, không có traffic thật và không nối với GitHub Actions.

```bash
python -m pip install -r requirements-registry.txt
python registry_demo.py
```

Script dùng SQLite và artifact cục bộ trong `.eta_mlflow/`:

1. Fit lại hai model trên tập train, ghi hai lần chạy vào experiment `eta-lab`, rồi đăng ký hai version cùng tên **`eta-model`**.
2. Đặt `champion` trỏ tới baseline, `challenger` trỏ tới ứng viên. Nạp `models:/eta-model@champion` và dự báo hai đơn thử.
3. Giả lập **promote**: trỏ `champion` sang ứng viên, **nạp lại** rồi dự báo cùng hai đơn.
4. Giả lập **rollback**: trỏ `champion` về baseline, **nạp lại** rồi so kết quả với bước 2.

Đọc ba dòng **Trước promote**, **Sau promote** và **Sau rollback + reload**. Với CSV gốc, dự báo lần lượt khoảng **`[19.42, 30.03]` → `[18.34, 34.75]` → `[19.42, 30.03]`** (phút), rồi hiện **`REGISTRY OK`**. DB mới tạo version **1 và 2**; chạy thêm một lần trên cùng DB tạo **3 và 4**. Đọc version từ log thay vì chờ 7 và 8 như số minh họa trên slide. MLflow có thể in cảnh báo về type hints, cột số nguyên hoặc thông báo khởi tạo DB; nếu có `REGISTRY OK` và ba mốc dự báo đúng thì các thông báo đó không làm hỏng demo. Muốn tách một lượt chạy mới, có thể dùng `python registry_demo.py --store "$(mktemp -d)"`; khi đó DB không nằm trong `.eta_mlflow/` mặc định.

**Điểm cần dạy:** Đổi alias chỉ đổi nơi con trỏ trỏ tới. Tiến trình serving đã nạp model không tự đổi; cần reload và xác minh version. Registry demo chỉ xuất trung bình dự báo, còn `train.py` cũng có thể tính độ bất định. Nếu lỗi ở bước đổi đơn vị, rollback model mà giữ transform sai là chưa sửa được lỗi. Script chỉ chứng minh alias và reload trên máy, không xác nhận một rollout production an toàn. [Tài liệu MLflow Model Registry](https://mlflow.org/docs/latest/ml/model-registry/workflow/).

**Muốn xem bằng giao diện:** sau khi chạy script với đường dẫn mặc định, từ cùng thư mục demo:

```bash
mlflow server --backend-store-uri sqlite:///.eta_mlflow/eta.db --host 127.0.0.1 --port 5001
```

Mở [http://127.0.0.1:5001](http://127.0.0.1:5001), vào **Models → eta-model**, xem version và alias. Dừng bằng **Ctrl+C**. Trên Mac dùng cho buổi dạy, AirPlay Receiver chiếm cổng 5000 và trả HTTP 403; cổng 5001 đã kiểm thử thành công. Nếu 5001 bị chiếm trên máy khác, chọn cổng trống rồi đổi cả lệnh lẫn URL. Nếu dùng `--store`, thay đường dẫn SQLite bằng DB `eta.db` trong thư mục đã chọn. Chỉ nạp artifact do chính lab này sinh, không dùng model tuần tự hóa từ nguồn lạ.

## 6. Bản đồ mã nguồn

| File | Vai trò hoặc điểm đọc trước |
|---|---|
| `features.py` | `to_km()` chuẩn hóa mét/km và từ chối giá trị âm, không hữu hạn hoặc sai đơn vị. |
| `tests/test_features.py` | Đọc `test_met_sang_km` trước; các test khác bảo vệ dữ liệu và tách theo thời gian. |
| `data/eta_orders.csv`, `generate_data.py` | CSV có sẵn và script tái tạo dữ liệu giả lập. |
| `train.py` | `load_orders` → `time_split` → `fit_models` → `predict`/`predict_std`/`mae`. |
| `gate.py` | Cổng MAE toàn bộ và đơn xa; trả lỗi nếu không đạt. |
| `registry_demo.py` | `ETAModel` bọc hàm dự báo; `main()` đăng ký, đổi alias, reload và đối chiếu. |
| `requirements.txt`, `requirements-registry.txt` | Cài pytest cho phần cơ bản; cài thêm MLflow riêng cho registry. |
| `.github/workflows/ml-ci.yml`, `.gitignore` | Workflow khi có PR và danh sách file cục bộ không đưa vào Git. |
| `DEMO_OFFLINE.txt` | Log xanh/đỏ dự phòng cho giảng viên; không phải kết quả từ GitHub Actions. |

**Nếu vướng khi chạy:** `No module named pytest` hoặc `mlflow` → kiểm `python --version`, kích hoạt đúng `.venv`, rồi cài file requirements tương ứng. Không thấy `train.py` → kiểm `pwd` và chắc mình đã vào thư mục bên trong ZIP. Test vẫn đỏ sau khi sửa → kiểm đã lưu `features.py` ở bản tạm và nhánh mét đã chia 1.000. Registry chưa mở được UI → chạy script trước; nếu dùng `--store`, server phải trỏ cùng DB.

**Bài nộp:** log CI mô phỏng cục bộ hoặc PR thật, có cả lượt đỏ và lượt xanh. Nộp kèm kết quả quality gate và ảnh hoặc log cho thấy hai version, alias và dự báo khôi phục sau rollback. Giải thích ngắn: khi nào CI đỏ mới chặn merge, và tại sao sau khi đổi alias vẫn cần nạp lại model.
