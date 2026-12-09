# Day 23 · Báo cáo · nhánh ROBOT

- Họ tên: Lại Trọng Đức
- MSSV: 2A202604019
- Nhánh chính: ROBOT
- Nền tảng: `python 3.12.16 · numpy 2.5.5 · Linux x86_64`
- Dùng AI thế nào (nếu có): Có dùng trợ lý AI hỗ trợ đối chiếu công thức (cập nhật Kalman dạng Joseph, luật trộn ngoại hình BoT-SORT, homography quay), rà soát biên mảng NumPy và đối chiếu số liệu từ tệp kết quả; đã tự chạy kiểm tra toàn bộ unit test và hiểu rõ từng dòng mã trong `solution.py` cũng như ý nghĩa từng con số trong báo cáo.

## 1. TODO

Kết quả `python -m pytest -q tests`: `27 passed in 0.52s` (toàn bộ 8 TODO và bonus `test_bonus_reid_lookup` đều qua).

Một TODO khó nhất và lỗi dễ mắc ban đầu: `TODO 4 (associate)` — lỗi lọc cặp có `cost > max_cost` *sau* khi gọi `linear_sum_assignment` thay vì thay bằng `INF_COST` *trước* khi giải. Với ma trận `[[0.49, 0.51], [0.0, 0.49]]` và `max_cost = 0.5`, nếu không gán `INF_COST` trước, Hungarian chọn `(0, 1)` và `(1, 0)` (tổng `0.51`), rồi bước lọc sau loại mất `(0, 1)` khiến chỉ còn 1 cặp thay vì 2 cặp hợp lệ `(0, 0)` và `(1, 1)`; khắc phục bằng `np.where(c > max_cost, INF_COST, c)` trước khi giải rồi mới lọc lại cặp `<= max_cost`.

## 2. Bộ lọc · thí nghiệm A

**Dự đoán ban đầu**: Tôi đoán HOTA trung bình (tuning, normal) cao nhất ở nhóm q lớn (1.2 hoặc 2.4) kết hợp r trung bình (0.03 hoặc 0.06), vì khi chưa bật bù chuyển động camera (CMC), cú quay của robot làm box trượt ngang đột ngột như gia tốc lớn; q cao giúp Kalman giảm tin vào dự đoán và bám theo phép đo kịp thời, tránh tụt IoU dưới gate 0.2, đồng thời giữ NIS_mean gần 4 hơn so với q thấp.

| | cấu hình | HOTA tuning | HOTA eval | NIS_mean eval |
|---|---|---:|---:|---:|
| mặc định | `q 0.6 · r 0.06` | 0.2899 | 0.2882 | 2.5690 |
| chọn | `q 1.2 · r 0.015` | 0.3238 | 0.3175 | 13.4680 |

(Mọi giá trị trên là trung bình 4 seed ở mật độ `normal`.)

- **NIS trung bình (các lần update đã ghép) so với 4 (số chiều phép đo `[cx, cy, w, h]`)**: Cấu hình chọn có `NIS_mean = 13.4680` (`NIS_in95 = 0.7075`, eval, normal, trung bình 4 seed), cao hơn hẳn mức chuẩn `4.0`. Bộ lọc đang **tự tin quá mức** (underestimating uncertainty) vì đặt nhiễu đo rất nhỏ (`r = 0.015`) trong khi chưa có CMC bù cú quay robot. Ngoài ra, **gate IoU ≥ 0.2 và phép ghép cặp** tác động hai chiều lên NIS: các cặp có innovation quá lớn bị gate loại trước khi update nên không lọt vào mẫu tính NIS (selection bias kéo NIS thực đo xuống thấp hơn sai lệch toàn cục), ngược lại những trường hợp ghép nhầm sang người khác làm innovation nhảy vọt và đẩy `NIS_mean` tăng cao.
- **So hai ô cùng tỉ lệ `q / r` trên lưới A (tuning, normal, trung bình 4 seed)**:
  - Nhóm `q / r = 80`: `q 1.2 · r 0.015` cho HOTA `0.3238`, `NIS_mean = 12.9768` (`NIS_in95 = 0.7050`); còn `q 2.4 · r 0.03` cho HOTA `0.3237`, `NIS_mean = 3.4137` (`NIS_in95 = 0.8455`).
  - Nhóm `q / r = 40` cũng cho quy luật tương tự: `q 0.6 · r 0.015` (HOTA `0.3186`, NIS `18.2175`), `q 1.2 · r 0.03` (HOTA `0.3187`, NIS `4.7570`), `q 2.4 · r 0.06` (HOTA `0.3183`, NIS `1.2730`).
  - Giải thích: khi nhân đồng thời `q` và `r` lên $c = 2$ lần, cả $Q$ và $R$ đều tăng $c^2 = 4$ lần. Vì vậy tỉ số hiệp phương sai giữa dự đoán và phép đo giữ nguyên, kéo theo Kalman gain $K = P H^T (H P H^T + R)^{-1}$ và quỹ đạo cập nhật hầu như bất biến $\Rightarrow$ HOTA gần như không đổi (`0.3238` vs `0.3237`). Ngược lại, $S = H P H^T + R$ tăng gấp $c^2 = 4$ lần trong khi innovation $y$ không đổi, nên $\text{NIS} = y^T S^{-1} y$ giảm xấp xỉ 4 lần (`12.9768 → 3.4137`).
- **Đối chiếu dự đoán**: Dự đoán đúng về xu hướng `q` lớn (`1.2` hoặc `2.4`) vượt trội so với mặc định (`0.3238` vs `0.2899` trên tuning) nhờ giảm độ trễ khi robot quay. Tuy nhiên dự đoán chưa lường trước được hiệu ứng bất biến theo tỉ lệ `q / r`: vì $r = 0.015$ đi cùng $q = 1.2$ cho HOTA tuning cao hơn `q 2.4 · r 0.03` đúng `0.0001` (`0.3238` vs `0.3237`), runner đã chọn ô `r = 0.015` khiến `NIS_mean` vọt lên `13.4680` thay vì gần 4.

## 3. Liên kết · thí nghiệm B

**Dự đoán ban đầu**: Tôi đoán bậc + bù chuyển động camera (CMC) tăng HOTA (eval, normal) mạnh nhất và tổ hợp + ReID + CMC đạt HOTA và IDF1 cao nhất ở cả normal lẫn dense, vì khi robot quay toàn bộ box trượt ngang khiến IoU sụt dưới gate nên CMC cứu hầu hết track cùng lúc; Hungarian chỉ nhỉnh hơn greedy rất ít do gate IoU đã lọc thưa ứng viên, còn trên dense mật độ cắt nhau tăng nên ByteTrack và ReID đóng góp rõ hơn.

Bảng kết quả từ `results.json → B.eval_means` (trung bình 4 seed eval, với `q = 1.2, r = 0.015`):

| bậc | HOTA eval normal | IDF1 eval normal | IDSW eval normal | HOTA eval dense |
|---|---:|---:|---:|---:|
| IoU · greedy · 1 tầng | 0.3085 | 0.3602 | 146.25 | 0.2710 |
| IoU · Hungarian · 1 tầng | 0.3075 | 0.3585 | 146.50 | 0.2709 |
| + ByteTrack 2 tầng | 0.3175 | 0.3668 | 160.00 | 0.2764 |
| + ngoại hình (ReID) | 0.3163 | 0.3646 | 153.00 | 0.2850 |
| + bù chuyển động camera | 0.3827 | 0.4168 | 94.25 | 0.3298 |
| + ReID + CMC | 0.3872 | 0.4207 | 85.25 | 0.3345 |

- **Bậc tăng HOTA nhiều nhất và cơ chế**: Đúng như dự đoán, bậc `+ bù chuyển động camera` (CMC, bật trên nền ByteTrack 2 tầng) tạo bước nhảy lớn nhất trên eval normal: HOTA tăng `+0.0652` (`0.3175 → 0.3827`), `DetA` tăng `0.4826 → 0.5740`, `AssA` tăng `0.2093 → 0.2562`, và `IDSW` giảm mạnh từ `160.00` xuống `94.25`. Cơ chế: khi robot quay ~0.5 rad/s (tương ứng ~0.05 rad/khung ở 10 Hz), cả ảnh dịch ngang $f \tan(0.05) \approx 30\text{ px}$ mỗi khung; với người ở xa (box hẹp ~25–30 px), không có CMC thì box dự đoán KF trượt hoàn toàn ra ngoài gate `IoU ≥ 0.2`, gây mất dấu hàng loạt rồi tạo ID mới. `cmc_warp` dời tâm box đúng theo `rotation_homography` trước khi tính IoU, giữ liên kết liên tục và giảm cả `NIS_mean` (`13.4680 → 9.6155` eval normal). Kết hợp cả hai ở `+ ReID + CMC` đạt đỉnh `0.3872` HOTA (`IDF1 = 0.4207`, `IDSW = 85.25`).
- **Hungarian so với greedy**: Trên eval normal, Hungarian chỉ chênh `-0.0010` HOTA so với greedy (`0.3075` vs `0.3085`, `IDF1` `0.3585` vs `0.3602`, `IDSW` `146.50` vs `146.25`); trên eval dense cũng gần như trùng nhau (`0.2709` vs `0.2710` HOTA). Lý do là sau khi áp gate `IoU ≥ 0.2` (cảnh không quá dày đặc box chồng chéo từng đôi một theo kiểu hoán vị xung đột), đồ thị lưỡng phân phần lớn phân rã thành các thành phần rời nhau hoặc mỗi hàng chỉ còn 0–1 ứng viên hợp lệ, nên tối ưu cục bộ của greedy và tối ưu toàn cục của Hungarian cho kết quả gần như giống hệt nhau.
- **Kết quả `dense` có đổi kết luận không**: Không đổi kết luận về bậc quan trọng nhất và cấu hình tốt nhất — `+ CMC` vẫn là bước nhảy lớn nhất (`0.2764 → 0.3298`, `+0.0534` HOTA) và `+ ReID + CMC` vẫn cao nhất (`HOTA = 0.3345`, `IDF1 = 0.3765`, `IDSW = 134.75`). Điểm khác biệt đúng như dự đoán là đóng góp riêng của `+ ngoại hình (ReID)`: trên `normal`, thêm ReID khi chưa có CMC làm HOTA giảm nhẹ (`0.3175 → 0.3163`), còn trên `dense` nó giúp HOTA tăng rõ (`0.2764 → 0.2850`, `+0.0086`, `IDF1` `0.3242 → 0.3350`), vì cảnh đông người có nhiều pha cắt ngang và che khuất gần nhau khiến vector ngoại hình phát huy tác dụng phân biệt danh tính.

## 4. Vòng đời · thí nghiệm C

**Dự đoán ban đầu**: Tôi đoán cấu hình n_init=3 kết hợp max_age=30 hoặc 60 đạt HOTA trung bình (tuning, normal) cao nhất, vì n_init=1 cho phép detection nhiễu thành track sớm làm tăng FP, còn n_init=5 làm trễ xác nhận gây mất Recall; trong khi max_age=5 xoá track quá nhanh khi người bị cột hoặc người khác che khuất làm tăng IDSW và giảm IDF1, còn max_age=30 đến 60 đủ giữ track qua quãng che ngắn.

- **Cấu hình chọn, FP và IDSW so với mặc định (eval, normal, trung bình 4 seed)**:
  - Mặc định (`n_init 3 · max_age 30`): `HOTA = 0.3872`, `DetA = 0.5752`, `AssA = 0.2618`, `IDF1 = 0.4207`, `MOTA = 0.6496`, `FP = 3.25`, `IDSW = 85.25`.
  - Cấu hình chọn (`n_init 1 · max_age 30`): `HOTA = 0.4033`, `DetA = 0.6142`, `AssA = 0.2659`, `IDF1 = 0.4226`, `MOTA = 0.6934`, `FP = 7.75`, `IDSW = 94.75`.
- **Đánh đổi quan sát được (tuning, normal, trung bình 4 seed) và đối chiếu dự đoán**:
  - `n_init` nhỏ (`n_init = 1` với `max_age = 30`) xuất track ngay khung đầu nên loại bỏ độ trễ xác nhận 2 khung (`DetRe` tăng từ `0.5767` lên `0.6140`, `DetA` `0.5622 → 0.5951`), đổi lại `FP` tăng từ `5.25` lên `28.75` và `IDSW` tăng `77.75 → 88.50` vì track mới mở dễ bám nhầm khi vừa xuất hiện. Ngược lại `n_init = 5` hạ `FP` còn `4.25` và `IDSW` còn `70.00`, nhưng làm `DetRe` tụt xuống `0.5362` (`HOTA = 0.3771`).
  - `max_age` ngắn (`max_age = 5` với `n_init = 3`) xoá track sau chỉ 0.5 s bị che nên `IDSW` tăng lên `94.00` và `IDF1` rơi từ `0.4414` xuống `0.3932` (`HOTA = 0.3629`). Kéo dài `max_age = 30` hoặc `60` giữ được track qua quãng che ngắn (`IDSW` giảm còn `77.75` và `77.25`, `IDF1` đạt `0.4414` và `0.4440`).
  - So với dự đoán: đoán đúng `max_age = 30` tốt hơn `5` và tương đương `60`, nhưng sai ở `n_init` vì ngưỡng `new_thresh = 0.7` của hệ thống đã lọc khá sạch detection giả, nên phần lợi `DetA` của `n_init = 1` vượt trội so với phần phạt `FP` và `IDSW`.

## 5. Lỗi còn lại · diagnose và trình xem

Bảng `diagnose` từ `results/diagnose_tuning.csv` (cấu hình chọn ở C: `n_init 1 · max_age 30`, split `tuning`, mật độ `normal`):

| seed | id_changes | swap_0gap | gap_2_29 | reentry_30plus | while_turning | lookalike | lost_tracks |
|---|---:|---:|---:|---:|---:|---:|---:|
| 542922 | 85 | 5 | 36 | 44 | 56 | 5 | 243 |
| 747838 | 102 | 9 | 52 | 41 | 62 | 7 | 240 |
| 124948 | 83 | 8 | 29 | 46 | 66 | 8 | 171 |
| 331747 | 110 | 6 | 52 | 52 | 67 | 9 | 247 |
| Tổng 4 seed | 380 | 28 | 169 | 183 | 251 | 29 | 901 |

- **Loại đổi ID nhiều nhất và giải thích**: Theo khoảng mất dấu, nhiều nhất là `reentry_30plus` (`183/380 = 48.2%`), bám sát bởi `gap_2_29` (`169/380 = 44.5%`), trong khi đổi trực tiếp `swap_0gap` chỉ có `28/380` (`7.4%`). Theo cờ ngữ cảnh, `while_turning` chiếm tới `251/380` (`66.1%`). Cơ chế: khi robot quay, người ở gần hai rìa ảnh tạm thời lọt ra ngoài góc nhìn camera hơn 3 s (≥ 30 khung), vượt quá `max_age = 30` nên track bị xoá hẳn; khi robot quay lại hoặc người bước vào khung hình lần nữa, tracker buộc phải cấp ID mới. Với nhóm `gap_2_29`, người bị cột hoặc người khác che khuất trong 0.2–2.9 s khiến Kalman dự đoán trôi sai vị trí trên ảnh (vì không biết độ sâu và robot đang tiến/quay) dẫn tới trượt khỏi gate IoU lúc lộ ra.
- **Ví dụ cụ thể từ `results/diagnose_tuning_events.csv` kiểm tra trên trình xem (`view_tuning0_normal.html`)**:
  - **Seed `542922`, `t = 8.3 s` (khung `83`), `person = 3`, đổi ID `#13 → #19`, `gap_frames = 30`, `turning = True`, `lookalike = False`**.
  - Diễn biến từng khung: ở `t = 5.2–5.3 s` (khung 52–53), người 3 đi ra sát rìa trái khung hình (`gt_box = [-7.6, 332.2, 15.9, 407.0]`, `yaw_rate = -0.02 rad/s`) rồi rời khỏi tầm nhìn. Trong khoảng `t = 8.1–8.3 s`, robot quay trái với `yaw_rate = 0.43–0.55 rad/s` kéo người 3 trở lại bên trái khung hình (`t = 8.3 s`, `gt_box = [118.5, 327.7, 145.8, 414.7]`). Vì khoảng mất dấu là `30` khung (track `#13` đã hết hạn hoặc box dự đoán không khớp gate), tracker sinh mới track `#19` thay vì nối lại `#13`.
- **Tracker cần thêm thông tin gì để sửa lỗi này**: Để sửa `reentry_30plus`, tracker cần **bộ nhớ ngoại hình dài hạn (gallery)** lưu vector EMA của các track `confirmed` đã xoá để đối chiếu khi người tái xuất hiện (được thử nghiệm ở Thí nghiệm D / Bonus). Để sửa thêm `gap_2_29` khi bị cột che trong lúc robot chuyển động, cần ước lượng vị trí 3D/độ sâu kết hợp đủ cả vận tốc tiến `v` từ odometry thay vì chỉ bù thuần góc quay `yaw_rate` trên ảnh 2D.

## 6. Thí nghiệm D (mở)

- **Giả thuyết**: Giả thuyết: bật bộ nhớ Re-ID dài hạn (reid_memory > 0, giữ đặc trưng EMA của track confirmed đã xoá) trên cấu hình chọn ở C sẽ tăng HOTA và IDF1 (đặc biệt AssA) ở cả normal và dense, vì kết quả diagnose cho thấy 183/380 (48.2%) lần đổi ID là nhóm reentry_30plus khi người ra khỏi khung lúc robot quay rồi quay lại sau hơn 3 giây nên track cũ đã bị xoá; tuy nhiên IDSW có thể không giảm đều hoặc phát sinh gán nhầm ở cặp người mặc giống nhau (lookalike) do khoảng cách ngoại hình của họ nhỏ hơn ngưỡng reid_dist=0.15.
- **Các lần thử trên tuning (so với `C-chosen`: HOTA tuning normal `0.4076`, dense `0.3476`)**:
  - `reid-150` (`reid_memory = 150`, nhớ 15 s): HOTA tuning normal `0.4649`, IDF1 `0.5450`, IDSW `63.25`; tuning dense `0.4110`, IDF1 `0.4951`, IDSW `115.25`.
  - `reid-300` (`reid_memory = 300`, nhớ 30 s): HOTA tuning normal `0.4749`, IDF1 `0.5657`, IDSW `60.75`; tuning dense `0.4247`, IDF1 `0.5197`, IDSW `110.25`.
  - `reid-600` (`reid_memory = 600`, nhớ 60 s): HOTA tuning normal `0.4853`, IDF1 `0.5869`, IDSW `59.25`; tuning dense `0.4301`, IDF1 `0.5304`, IDSW `109.00`.
  - Lý do chọn `reid-600` cho `--final`: đạt HOTA và IDF1 cao nhất trên cả `tuning|normal` (`0.4853`) lẫn `tuning|dense` (`0.4301`), vì một kịch bản dài 600 khung (60 s) và người quay lại khung hình có thể xảy ra sau hơn 30 s.
- **Thay đổi** ([configs/D-reid-600.json](../../src/robot/configs/D-reid-600.json)):

```json
{
  "reid_memory": 600
}
```

| | HOTA tuning normal | HOTA tuning dense | HOTA eval normal | HOTA eval dense | IDSW eval normal |
|---|---:|---:|---:|---:|---:|
| C-chosen | 0.4076 | 0.3476 | 0.4033 | 0.3513 | 94.75 |
| reid-600 | 0.4853 | 0.4301 | 0.4988 | 0.4403 | 66.75 |

- **Kết luận và cơ chế**: Giả thuyết được xác nhận rõ rệt trên cả tuning lẫn eval: `reid-600` tăng HOTA eval normal thêm `+0.0955` (`0.4033 → 0.4988`, nhờ `AssA` nhảy vọt từ `0.2659` lên `0.4075`), IDF1 tăng `+0.1795` (`0.4226 → 0.6021`), IDSW giảm từ `94.75` xuống `66.75`; tương tự trên eval dense, HOTA tăng `+0.0890` (`0.3513 → 0.4403`), IDF1 tăng `+0.1634` (`0.3824 → 0.5458`), IDSW giảm `155.50 → 114.00`. Kiểm tra lại `diagnose` trên 4 seed tuning (normal) cho thấy tổng số lần đổi ID giảm từ `380` xuống `264`, trong đó riêng nhóm `reentry_30plus` giảm mạnh từ `183` xuống `67` (giảm 116 lần) và `while_turning` giảm từ `251` xuống `140`, chứng tỏ `reid_lookup` đã khôi phục đúng phần lớn danh tính sau khi người ra vào khung hình khi robot quay.

## 7. Metric

Một cặp đối chiếu tiêu biểu trong kết quả của bài là **`C-chosen` so với `reid-600` (eval, normal, trung bình 4 seed)**:
- `MOTA` hầu như đứng yên, chỉ nhích `+0.0058` (`0.6934 → 0.6992`), vì `TP` (`3488.25`), `FN` (`1399.75`) và `FP` (`7.75`) hoàn toàn giống hệt nhau; `IDSW` giảm từ `94.75` xuống `66.75` chỉ đóng góp $\Delta\text{IDSW}/\text{GT} = 28 / 4888 \approx 0.0057$ vào MOTA.
- Ngược lại, `IDF1` nhảy vọt `+0.1795` (`0.4226 → 0.6021`) và `HOTA` tăng `+0.0955` (`0.4033 → 0.4988`, nhờ `AssA` `0.2659 → 0.4075`).
- Nguyên nhân: `MOTA = 1 − (FN + FP + IDSW) / GT` chỉ tính chất lượng phát hiện theo từng khung và chỉ phạt 1 đơn vị cho mỗi lần đứt/đổi ID bất kể sau đó track giữ ID mới bao lâu; trong khi `IDF1` ghép mỗi người thật với **một** ID track duy nhất cho toàn bộ chuỗi 600 khung, nên khôi phục lại ID cũ qua `reid_memory` biến các nửa sau quỹ đạo từ `IDFN`/`IDFP` thành `IDTP` (`1768.0 → 2520.25`), phản ánh đúng độ bền danh tính xuyên suốt mà MOTA bỏ sót.

(Một chiều ngược lại cũng thấy ở Thí nghiệm C trên tuning normal: `n_init 1 · max_age 5` có `MOTA = 0.6573` cao hơn `n_init 3 · max_age 30` là `0.6309` nhờ `TP` cao hơn, nhưng `IDF1` lại thấp hơn hẳn: `0.3942` so với `0.4414` do track bị xoá và tạo lại liên tục.)

## 8. Bonus · Re-ID dài hạn (`reid_lookup`)

- Hàm `reid_lookup` đã được cài đặt và vượt qua `test_bonus_reid_lookup` trong `tests/test_todos.py`.
- Bật `reid_memory = 600` (cùng `appearance = True`, `reid_dist = 0.15`) trong Thí nghiệm D cho bảng so sánh trên eval (trung bình 4 seed):

| Cấu hình & mật độ | HOTA | AssA | AssRe | AssPr | IDF1 | IDSW | MOTA |
|---|---:|---:|---:|---:|---:|---:|---:|
| C-chosen · eval · normal | 0.4033 | 0.2659 | 0.2772 | 0.8197 | 0.4226 | 94.75 | 0.6934 |
| reid-600 · eval · normal | 0.4988 | 0.4075 | 0.4338 | 0.7737 | 0.6021 | 66.75 | 0.6992 |
| C-chosen · eval · dense | 0.3513 | 0.2245 | 0.2365 | 0.8019 | 0.3824 | 155.50 | 0.6175 |
| reid-600 · eval · dense | 0.4403 | 0.3531 | 0.3776 | 0.7611 | 0.5458 | 114.00 | 0.6234 |

- **Soi trường hợp hai người mặc giống nhau (`twins` / `lookalike`)**:
  - Trên 4 seed tuning (normal), trong tổng số `180` lần `reid_lookup` khôi phục ID từ `gallery`, có `162` lần khôi phục đúng người cũ, `10` lần nhận nhầm giữa người lạ do nhiễu đặc trưng, và **3 lần gán chéo trực tiếp giữa cặp mặc giống nhau (`twins`)**:
    1. Seed `747838`, cặp `twins (0, 1)`: lúc `t = 43.4 s` (`1 - cos = 0.0600`) và lặp lại lúc `t = 54.9 s` (`1 - cos = 0.0399`), track `#10` vốn thuộc người `0` sau khi bị xoá đã được `reid_lookup` cấp nhầm cho người `1`.
    2. Seed `124948`, cặp `twins (24, 25)`: lúc `t = 20.5 s` (`1 - cos = 0.1319 <= 0.15`), track `#15` vốn thuộc người `25` bị cấp nhầm cho người `24`.
  - Hệ quả này thể hiện rõ ở cột `AssPr` (Association Precision): khi bật `reid_memory=600`, `AssRe` tăng rất mạnh (`0.2772 → 0.4338` eval normal), nhưng `AssPr` giảm từ `0.8197` xuống `0.7737` (và trên dense giảm `0.8019 → 0.7611`) vì một phần ID tái sử dụng đã nối hai người mặc giống nhau (hoặc có đặc trưng gần nhau) thành cùng một track ID. Tuy vậy, độ lợi thu hồi `reentry_30plus` vẫn áp đảo sai số gán nhầm nên cả `HOTA`, `IDF1` và `IDSW` đều cải thiện rõ rệt.
