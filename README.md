# pctsp-lab — Prize-Collecting TSP và cut relaxation dưới mốc 3/2

Mô phỏng chính xác quy mô nhỏ (thư viện chuẩn Python, `Fraction`) cho bài
toán trong abstract arXiv:2612.37730, *Prize-Collecting TSP below 3/2*
(Morteza Alimi, nộp 22/12/2026). Chỉ abstract được đọc, nên thuật toán
của bài báo (cây primal–dual ngân sách tỉ lệ penalty, parity join có
detour tiết kiệm penalty, discount họ laminar, threshold rounding,
kiểm chứng Lean 4 — khẳng định của tác giả, chưa tái lập) **không**
được cài lại; lab tái dựng tường minh các đối tượng xung quanh và đo
chúng bằng oracle chính xác.

## Mô hình tái dựng

- Metric PCTSP: depot đỉnh 0, chi phí = độ dài vòng kín + penalty các
  đỉnh bị bỏ. Khoảng cách Manhattan trên lưới nguyên (hoặc metric đồ
  thị tường minh), penalty nguyên.
- **OPT chính xác** bằng Held–Karp DP trên mọi tập con chứa depot, đối
  chiếu oracle liệt kê hoán vị.
- **Cut relaxation** dạng từng đỉnh:
  `min Σ c_e x_e + Σ π_v z_v` với `x(δ(S)) + 2z_v ≥ 2` cho mọi
  `S ∌ 0`, `v ∈ S`. Giải chính xác bằng constraint generation
  (separation vét cạn tập con) + simplex `Fraction` trên đối ngẫu;
  nghiệm nguyên/thứ cấp kèm chứng chỉ khả thi hai phía + mục tiêu bằng
  nhau, kiểm tra trước khi trả về.
- Heuristic: primal–dual moat-growing kiểu Goemans–Williamson (ngân
  sách component = tổng penalty, cạnh chặt tại `c_e/2`, tỉa lá),
  Christofides, threshold rounding trên nghiệm LP, local search
  drop/add với tour tập con chính xác, oracle detour join chính xác
  (mỗi cạnh join được đi vòng qua một đỉnh ngoài cây để tiết kiệm
  penalty của nó).

## Phát hiện chính (số đo của lab, không phải của bài báo)

- **LP nguyên trên gần như mọi instance ngẫu nhiên nhỏ**: gap OPT/LP
  đúng 1,000 ở 24/24 Manhattan n=10, 24/24 penalty nhỏ, 16/16 Euclid
  n=9, nghiệm LP không phân số; chỉ khi penalty lớn (50–200) mới xuất
  hiện gap tối đa 1,015. Gap thật cần cấu trúc: metric Petersen cho
  OPT 11 / LP 10 = **1,100** ở mọi penalty ≥ 2 (x_e = 2/3 trên cạnh
  Petersen), còn penalty 1 thì bỏ hết, gap 1.
- **Dạng LP yếu phá mốc 3/2**: thay `2z_v` từng đỉnh bằng
  `2Σ_{v∈S} z_v` cho phép cắt đứt cả cụm chỉ trả tổng z = 1 rải ra;
  gap dạng yếu trung bình 1,127, tối đa **1,511 > 3/2** (68/45) trên
  48 instance — đúng chỗ phân biệt "natural cut relaxation" của bài
  báo với dạng yếu hơn. Lab bắt được điều này vì gap vượt 3/2 mâu
  thuẫn khẳng định thuật toán 3/2 so LP.
- **Primal–dual sụp khi penalty nhỏ, threshold rounding thì không**:
  penalty 1–5 (OPT thăm 0,1/8 đỉnh) tỉ lệ so LP của GW trung bình
  2,368 tối đa 3,947 (không tỉa lá: 3,401/4,842) vì các component
  penalty nhỏ **gộp ngân sách** để nối vào cây rồi tour phải thăm hết;
  Christofides thăm tất cả còn tệ hơn (3,243/4,316). Threshold
  rounding trên LP đạt đúng OPT ở mọi instance thang này, và τ không
  quan trọng (z nguyên 0/1 nên mọi τ ∈ (0,1] cho cùng một tập).
- **Thang penalty vừa/lớn mọi thứ dưới 3/2 thoải mái**: penalty 1–40
  GW 1,148/1,353, Christofides 1,064/1,318, threshold 1,024/1,121;
  cộng local search drop/add đưa GW và threshold về đúng OPT ở cả
  hai thang vừa/lớn. Điểm khó của bài báo không nằm ở instance ngẫu
  nhiên nhỏ mà ở bảo đảm xấu nhất.
- **Detour join chỉ có giá trị khi cây chưa chứa đỉnh đáng thăm**:
  cây trên LP support thì detour tiết kiệm 0/30 instance (đỉnh ngoài
  là đỉnh OPT đã quyết trả penalty); cây chỉ trên nửa penalty cao thì
  detour tiết kiệm 30/30, trung bình 29,8 — gấp 1,307 lần chi phí
  join thường, tức join ròng có thể âm. Đây là lý do bài báo cần
  discount họ laminar để không đếm trùng phần tiết kiệm.
- **Constraint generation rất thưa**: chỉ ~14–17 ràng buộc được sinh
  trong tổng số 448–2.304 ràng buộc (S, v) tại n=8–10; x-support
  trung bình ~n−0,3 cạnh.
- **Giảm ε³/16 là cực nhỏ**: ε=0,1 cho gain 6,25×10⁻⁵, ε=0,01 cho
  6,25×10⁻⁸ — "below 3/2" của PCTSP qua đường giảm này là khẳng định
  tiệm cận, không phải cải thiện đo được ở quy mô thực tế.

## Chạy

```bash
python3 -m unittest discover -s tests   # 19 test
python3 -m benchmarks.bench             # 8 bảng, ~2,5 phút
```

## English summary

Exact small-instance laboratory for metric prize-collecting TSP around
arXiv:2612.37730 (abstract only; the paper's algorithm is not
reproduced). OPT by Held–Karp subset DP; the per-vertex cut relaxation
solved exactly by constraint generation with a Fraction simplex and a
primal/dual optimality certificate; Goemans–Williamson style
moat-growing, Christofides, LP threshold rounding, drop/add local
search, and an exact penalty-saving detour-join oracle. Findings: the
cut LP is integral on essentially all small random instances (gap
exactly 1.000), while the Petersen metric gives gap 11/10; the weaker
aggregate-z relaxation breaks 3/2 (gap up to 68/45); moat-growing
collapses at small penalties through budget pooling (ratio up to 3.95
vs LP) where threshold rounding is exact; detour joins pay off only
when the tree excludes worthwhile vertices (mean saving 1.31× the
plain join cost there, zero on LP support).

## Giấy phép

MIT — xem `LICENSE`.
