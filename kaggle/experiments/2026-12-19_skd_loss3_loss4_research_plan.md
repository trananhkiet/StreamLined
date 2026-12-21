# SKD Loss3 / Loss4 — kế hoạch nghiên cứu, training và ablation

**Ngày:** 2026-12-19 · **Trạng thái:** PROPOSED (chưa implement, chưa submit training)  
**Mục tiêu:** kiểm chứng cơ chế của directional loss (BC/DIR, gọi là Loss3), cải thiện Loss3 hoặc thêm Loss4 có ích cho student mà không tăng chi phí inference.  
**Phạm vi:** CIFAR-100, ResNet56 → ResNet20 trước; ResNet110 → ResNet32 để kiểm tra khả năng tổng quát.  
**Nguyên tắc:** một thay đổi mỗi phép đối chứng, ưu tiên chẩn đoán rẻ trước full training; không chạy lại hướng đã thất bại nếu không sửa được confound. Các ID mới đều có tiền tố N để không trùng A–L trong repo.

## 0. Research question và tiêu chí thành công

- **RQ1 (mechanism):** BC có truyền đúng quan hệ giữa các mẫu hay chủ yếu tác động như regularization / gradient scaling?
- **RQ2 (Loss3):** một geometry không phụ thuộc logit shift, metric covariance có scale ổn định, và quan hệ được chọn đúng có cho tín hiệu tốt hơn BC gốc không?
- **RQ3 (Loss4):** kiến thức trên trục class, cấu trúc toàn dataset hoặc phản ứng trước augmentation có cải thiện CE + KD + BC không?
- **RQ4 (generalization):** lợi ích có lặp lại ở nhiều seed, teacher/student pair và không đòi thêm tham số inference không?

Mục tiêu thực dụng (đề xuất, **không phải kết quả**): cải thiện ≥ 0.3–0.4 điểm % top-1 validation so với baseline matched, cùng chiều ở final/TB10; xác nhận bằng ≥3 seed ghép cặp rồi thêm một cặp kiến trúc. Không dùng một lần best test cao để tuyên bố thành công. Kể cả kết quả âm, cần báo cáo cơ chế và giới hạn.

## 1. Nền tảng toán học và code đang có

Xét logits $Z_s,Z_t\in\mathbb R^{B\times C}$, mỗi dòng là một ảnh; $U^m_i=Z^m_i/\|Z^m_i\|_2$ với $m\in\{s,t\}$. Loss SKD gồm CE, KL ở temperature $T$ (instance-wise knowledge) và DIR/BC (direction-wise knowledge).

$$G_m=U_mU_m^\top,\quad D=(G_s-G_t)/q$$

Code hiện hành đặt $q=C$ nếu `GRAM_DIV=0`, $q=1$ nếu `GRAM_DIV=1`, và:

$$\Sigma_D=\operatorname{Cov}(D^\top),\quad M=\Sigma_D+\lambda I,\qquad
L_{BC}=\frac1B\sum_i\sqrt{d_i^\top M^{-1}d_i}.$$

Ở đây ký hiệu Cov theo `torch.cov(D.T)`: coi hàng của D là observations, cột là biến; covariance $B\times B$ của các residual theo cột, divisor $B-1$. Code áp class-confidence mask sau khi BC đã reduce thành scalar, tức chỉ nhân hệ số bằng tỷ lệ mask (không thực sự chọn từng cặp). `raw_loss_terms` đã gồm scalar mask cho KD và BC; phân biệt **lambda BC** (hệ số loss, `LAMBDA_BC`) với **lambda Tikhonov** ($\lambda=0.1$, hiện cố định `CFG.tik`).

### 1.1. Tính chất và rủi ro

| Tính chất | Ý nghĩa | Rủi ro cần kiểm chứng |
|---|---|---|
| Cosine Gram | Học hướng giữa samples, bỏ norm từng logit | Không bất biến với dịch chuyển mỗi mẫu $z_i+k_i\mathbf1$, trong khi softmax bất biến |
| Gram đối xứng | Tương đồng hai mẫu (diagonal thường 1) | Không định hướng, chỉ local batch, bỏ phân biệt class identity nếu xét riêng Gram |
| Covariance residual | Whitening hướng có variance cao | Variance cao có thể do lỗi student hoặc pair noise; không đồng nghĩa không quan trọng |
| Mahalanobis động | Metric phụ thuộc residual hiện tại | Grad chạy qua cả D và metric, có thể bão hòa |
| Batch stochastic | Các cặp thay đổi mỗi iteration | Cov rank ≤ B−1; trộn weak/strong; rất ít same-class pairs (kỳ vọng ~20/2016 ở B=64, C=100 cân bằng) |

**Scaling identity:** nếu bỏ phép chia C và giữ nguyên objective về mặt toán học, phải đổi Tikhonov từ $\lambda$ thành $C^2\lambda$ (không đổi hệ số ngoài). Với C=100, 0.1 → 1000. Vì vậy bỏ /C nhưng giữ tik=0.1 đồng thời thay metric và độ mạnh gradient, không phải ablation một biến. Khi $\lambda$ lớn hơn phổ covariance nhiều, BC xấp xỉ mean row L2 norm chia $q\sqrt{\lambda}$.

**Saturation:** với residual scale $a$, metric tự chuẩn hóa có dạng $a/\sqrt{a^2\sigma^2+\lambda}$ trong một hướng. Gradient theo scale giảm ở vùng lớn. Stop-gradient metric giữ nguyên forward nhưng đổi backward; không mặc định là tốt hơn.

**Không độc lập hoàn toàn:** KD=0 (cùng input, T) suy ra centered logits teacher/student bằng nhau. Do đó nhiều loss phía dưới chủ yếu là inductive bias/ưu tiên gradient, không phải kiến thức độc lập mới. Feature distillation trên feature map thì thật sự có thể khai thác thông tin ngoài logits.

### 1.2. Đã có gì trong repo? Không lặp mù quáng

Đọc các log gốc dưới đây trước khi implement. Số liệu lịch sử dùng **best test / final test / mean last 10 test (TB10)**, có selection bias; không trộn với protocol validation mới.

| Experiment | Kết quả lịch sử (%) | Bài học / kế hoạch mới |
|---|---|---|
| [A3: lambda BC](2026-11-02_a3_lambda_bc_sweep.md) | B best 70.26; BC=0: 70.03; BC=2: 70.31 | Recipe cũ (teacher 71.59, 240 ep), 1 seed; BC nhỏ, chưa có bằng chứng mạnh |
| [B: Logit Standardization](2026-11-02_b_logit_standardization.md) | 68.87 (T4), 69.30 (T2) vs B 70.26 | **Chỉ đổi KL**, không đổi BC. Centered Gram (BC-only) vẫn là phép thử khác |
| [H1/H2: Reliability-weighted Gram](2026-11-09_h1_h2_reliability_weighted_gram.md) | H1 72.20/71.97/71.95 vs E4 seed 2021 72.10/71.70/71.73; H2 hủy | H1 nhân W vào D trước Cov; gradient BC ~1% KD; chưa đủ bằng chứng |
| [I1: bỏ /C](2026-11-11_i1_gram_div.md) | I1 72.06/71.77/71.88 vs F1 seed 2022 72.45/72.34/72.27 | `GRAM_DIV=1,LAMBDA_BC=1` tăng gradient, validation chưa dùng; train top-1 giảm 3.16 pp. **Không lặp I1**; thử metric ở matched gradient, bảo thủ về dose |
| [J1/J2](2026-11-12_j1_j2_controls.md) & [2 seed](2026-11-12_e4s2022_j2s2021.md) | J2 seed 2022 best 72.39 gần F1 72.45; 2 seed J2 kém F1 | J2 **xáo trọng số CE/KD per-sample**, KHÔNG xáo Gram. Chưa trả lời RQ1 |
| [F1b hai seed](2026-11-15_f1b_seed2021_f1c_dose.md) | E4 mean 72.11/71.77/71.83; F1b mean 72.44/72.19/72.22 | Đối chứng mạnh bổ sung; F1b tăng KD 0.6 đúng / 0.5 sai |
| [CV1](2026-11-16_cv_cross_view_kd.md) | 71.32/71.16/71.02 vs E4 seed 2022 72.11/71.84/71.92 | Thay toàn bộ target strong bằng weak làm xấu; tăng ~2.27× gradient KD trên strong. Delta mới giữ nguyên KD cùng view |
| [VS1](2026-11-17_vs1_view_shuffled_f1b.md), [VW1](2026-11-17_vw1_view_fixed_kd.md) | VS1 72.55/72.22/72.37; VW1 72.34/71.81/71.90 vs F1b 72.60/72.28/72.43 (s2022) | Correctness/view và regularization chưa tách hết; không mặc định teacher sai là vô ích |
| [R110→R32](2026-11-27_r110_r32_f1b_seeds_2023_2024.md) | E4 s2022 74.71/74.57/74.51; F1b mean 3 seed 74.74/74.41/74.47 | Chưa thấy gain; E4 chỉ 1 seed, thiếu paired controls |
| [L1–L4](2026-11-27_l1_l4_new_losses.md) | Không biến thể nào vượt F1b rõ ở seed 2022 | Không tiếp tục boost TCKD/NCKD/top2 khi chưa có giả thuyết mới |

## 2. Protocol cố định & vận hành

### 2.1. Baseline

- [ ] **N0a**: pin source commit, notebook, Python/PyTorch/CUDA/Docker, dataset version/hash, checkpoint teacher SHA-256; teacher frozen/eval/`no_grad`.
- [ ] **N0b**: chọn protocol E4 làm nền: teacher mdistiller ResNet56 (historical test top-1 72.41%), student ResNet20; B=64, SGD LR 0.1, momentum 0.9, wd 5e-4, T=4, CE/KD 0.5/0.5, 300 ep, LR milestones 100/188/250, gamma 0.1; weak+strong concatenation 1:1; `KD_MASK_MODE=scalar`, `KD_MASK_SELECT=low`, `LAMBDA_BC=-1` (0.5), `GRAM_DIV=0`, `LOGIT_STD=0`, `SAMPLE_WEIGHT_MODE=none`, `LOSS_MODE=skd`, `OPTIM_MODE=sgd`.
- [ ] **N0c**: tạo stratified split cố định từ CIFAR-100 train (ví dụ 450 train/50 val mỗi class = 45k/5k, split seed 42, lưu indices/hash). Tách **ID ảnh gốc trước augmentation**, không để 2 view của cùng ID qua hai split. Cả weak/strong chỉ lấy từ train split; validation deterministic crop-free normalization. Teacher pretrained hiện có có thể đã thấy toàn bộ 50k train, bao gồm holdout này: val vẫn hữu ích để chọn student nhưng không phải unseen với teacher. Ghi rõ caveat; cho confirm nghiêm ngặt nếu khả thi, dùng teacher train lại chỉ từ train split hoặc locked recipe full-train và test cuối.
- [ ] **N0d**: sửa `make_loaders/run_experiment` để validation mỗi epoch, chọn checkpoint bằng val (tie → epoch sớm hơn); không evaluate test trong quá trình chọn cấu hình. 300 epochs là matched protocol; 50–80 epochs probe với lịch LR theo tỷ lệ chỉ có giá trị sàng lọc (phải chạy đối chứng cùng lịch). Lưu best-val epoch, last và mean 10 epoch cuối (TB10). Official test mở sau khi khóa recipe; historical test-best chỉ là tham khảo.
- [ ] **N0e**: giữ seed model/init/data-order/augmentation giống nhau theo từng cặp, tách RNG cho pair shuffle/reliability/probe. Log đúng mean/std qua seed 2021/2022/2023 (thêm 2024–2025 khi chưa rõ). Không dùng seed khác để thay control. Chỉ chạy seed mới sau khi ghi kết quả seed đầu.
- [ ] **N0f**: baseline matched: N-B0=CE-only (giữ CE weight 0.5 cho component ablation; CE=1 là conventional baseline riêng nếu cần), N-B1=CE+KL theo recipe E4 (BC=0), N-B2=E4 nguyên bản, N-B3=F1b; chạy N-B1/N-B2 trước, N-B0/N-B3 khi có ứng viên. F1b có `SAMPLE_WEIGHT_MODE=teacher_correct SW_TRUST=0.6 SW_DISTRUST=0.5`; không mặc định giữ nguyên tác dụng khi đổi loss. DKD matched (và published DKD config riêng) để đối chiếu khi confirm.

### 2.2. Điểm tích hợp code

- Core thực nghiệm: [kaggle/streamlined_kd_cifar100.py](../streamlined_kd_cifar100.py): `Config`, `paper_skd_loss`, `raw_loss_terms`, `distillation_losses`, `probe_last_layer_grads`, `make_loaders`, `train_one_epoch`, `run_experiment`.
- Reference SKD: [Distiller/SKD.py](../../Distiller/SKD.py), [mdistiller/distillers/SKD.py](../../mdistiller/distillers/SKD.py). Không sửa default upstream trong bước exploratory.
- Existing env: `GRAM_DIV`, `GRAM_WEIGHT_MODE`, `GRAM_R_WRONG`, `LAMBDA_BC`, `GRAD_LOG_EVERY`, `CROSS_VIEW_KD` (chỉ phục vụ CV1; **không** dùng làm Loss4).
- Env **đề xuất, chưa có trong code**: `VAL_SPLIT_SEED`, `VAL_PER_CLASS`, `BC_GEOMETRY=raw|centered`, `BC_METRIC=legacy|row_l2|adaptive|shrinkage|teacher`, `BC_TIK`, `BC_KAPPA`, `BC_SHRINKAGE`, `BC_DETACH_COV`, `BC_TARGET=aligned|permuted`, `BC_PAIR_MODE=uniform|reliability|decoupled|topk`, `LOSS4_MODE=none|class_corr|prototype|delta_logit|delta_gram|feature_attention`, `LOSS4_WEIGHT`.
- Tách pure functions cho Gram, covariance, metric, masks, paired loss. Với legacy giữ logic chính xác; mới dùng float32 cho Gram/cov/Cholesky nếu AMP, solve triangular thay inverse nếu muốn (test forward/grad tương đương); clamp numerical negative nhỏ, safe sqrt ở zero, xử lý batch size 1 (legacy covariance undefined; mới skip BC có ghi log). Teacher metric/targets detach hoàn toàn. Không thay CE/KL/mask khi chỉ thử BC.
- Test regression bit-exact khi tất cả flag mới tắt (cùng logits/labels, vài bước SGD); cả E4 và F1b. Chỉ thêm `loss4` log khi bật, không làm sai trainer `sum(losses.values())`/DOT. Nếu chưa hỗ trợ DOT, reject Loss4+DOT thay vì âm thầm bỏ loss.
- Notebook builder đã có [make_variant_notebook.py](../make_variant_notebook.py): mỗi KEY=VAL thay đúng 1 default env; kiểm diff. Ví dụ baseline legacy (chưa thêm val flags):

```bash
python3 kaggle/make_variant_notebook.py kaggle/experiments/nb2_e4_seed2022.ipynb \
  SEED=2022 EPOCHS=300 TEACHER_SOURCE=mdistiller LR_MILESTONES=100,188,250 \
  TEACHER_ARCH=resnet56 STUDENT_ARCH=resnet20 BATCH_SIZE=64 LAMBDA_BC=-1
```

Sau khi implement N0c–d thêm flags validation vào lệnh. Không chạy lệnh này như một confirm run khi chưa có split. Attach `fedesoriano/cifar100` đúng metadata, kiểm dataset/teacher SHA-256 và GPU. Xem [Kaggle README](../README.md). Mỗi run dùng slug/version riêng, không overwrite checkpoint. Kiểm quota/link dataset trước submit, không tự retry vô hạn hoặc dùng account khác khi chưa được phép.

### 2.3. Preflight bắt buộc

- [ ] Synthetic B=64,C=100: Gram symmetric; diagonal ~1 (except constant/zero vector); permutation đồng thời hai Gram chỉ hoán vị D và metric, loss tương đương.
- [ ] Identity logits, constant/near-zero logits, B=1/2, mixed precision → forward/gradient hữu hạn, đúng shape; identical configurations cho BC gần 0 và gradient ổn định. Legacy edge cases chỉ ghi nhận, không silently sửa control.
- [ ] Dịch logit độc lập từng ảnh và scale dương: raw Gram bất biến scale nhưng không bắt buộc shift-invariant, centered Gram bất biến cả hai. Test cùng softmax/CE/KL.
- [ ] Phép bỏ /C + tik × C² equivalence: forward/gradient khớp tolerance FP32 (legacy nonzero D), không đổi CE/KL. Với detach option forward không đổi và gradient khác.
- [ ] Mask off-diagonal, reliability W=1 → uniform, empty same-class/topk group xử lý rõ; pair shuffle chỉ permute teacher Gram trong BC, CE/KL giữ nguyên.
- [ ] Checkpoint teacher eval, student train, không gradient vào teacher/prototype; probe không mutate optimizer/BN/RNG; actual weighted loss map đúng.
- [ ] CPU unit tests + 2-batch pipeline (template `ALLOW_CPU=1 EPOCHS=1 LIMIT_TRAIN_BATCHES=2 LIMIT_EVAL_BATCHES=2`, cần dataset cục bộ); GPU smoke 1 epoch, verify history/summary/checkpoint + resume. Full run phải bỏ mọi batch limit.

## 3. Phase N1 — phân tích cơ chế (chi phí thấp, làm trước khi train)

### 3.1. N1a — Spectrum, scale, gradient

- [ ] Dùng checkpoint student E4/F1b đã có ở early/mid/late (nếu chỉ còn best/last thì ghi giới hạn; không retrain chỉ để lấy checkpoint trước khi tận dụng cái có). Teacher frozen, 100–200 batch train reproducible + fixed diagnostic subset; tách thống kê clean/weak/strong/mixed.
- [ ] Đo Gram raw/centered, eigenvalues Cov(D) min/median/max/trace/B, effective rank, condition number metric, ratio $\lambda_{\max}(\Sigma_D)/\lambda$ và $\operatorname{tr}(\Sigma_D)/(B\lambda)$; relative weights $\lambda/(e_j+\lambda)$. Tỷ lệ rất nhỏ → whitening gần L2.
- [ ] Đo raw **và weighted** gradient norm của CE, KD, BC trên cùng logits/fc.weight và một block trước classifier, gradient cosine BC–CE / BC–KD / BC–(CE+KD); report median, IQR, fraction negative. Probe hiện có chỉ đo raw terms đã nhân scalar mask, không phản ánh F1b weighted CE/KD: phải bổ sung actual losses và log định nghĩa.
- [ ] Tính row-L2 tương ứng, adaptive/teacher/shrinkage metric và vector gradient cosine với BC gốc ngay trên checkpoint; so sánh khác biệt sau khi calibrate scale. Đo gradient qua full covariance và detach covariance; đo coefficient of variation qua batch.
- [ ] **Gate:** nếu phổ nhỏ (ví dụ max eig/tik <0.01 trên đa số batch), gradient angle BC~L2 >0.99, thì ưu tiên L2 control thay full Mahalanobis. Nếu BC conflict mạnh với CE+KD hoặc norm lớn làm train accuracy giảm (I1), không tăng weight một cách mù quáng.

### 3.2. N1b — Mối quan hệ nào đáng học?

- [ ] Phân B×B off-diagonal pairs theo same/different class; teacher đúng–đúng / đúng–sai / sai–sai; weak–weak / weak–strong / strong–strong; semantic neighbors (teacher top-k similarity), teacher softmax ground-truth confidence.
- [ ] Đo số lượng, phân phối G_t, residual mean/MAE, correlation teacher/student, top-k neighbor overlap, gradient norm/cosine từng nhóm (group loss normalized riêng). Liên hệ với teacher/student correctness, không suy ra nhân quả từ correlation.
- [ ] Đo logit mean per sample và magnitude, sai biệt raw Gram vs centered Gram khi thêm shift ngẫu nhiên; chọn H1 centering nếu shift effect thực tế đáng kể.
- [ ] Nếu group reliability không có tín hiệu riêng sau khi kiểm soát view, hạ ưu tiên N3. Nếu positive pairs rất ít nhưng sai lệch lớn, ưu tiên decoupling.

### 3.3. N1c — Calibrate signal thay vì chọn loss weight tùy ý

Cho $g_\mathrm{task}=\nabla_\theta (L_{CE}+L_{KD})$ theo weighted implementation và $g_3=\nabla_\theta L_3$ (bao gồm mask nếu có, không gồm coefficient mới). Trên fixed batches/calibration checkpoint, chọn coefficient sao cho median ratio gần $r$:

$$w_3 = r\,\frac{\operatorname{median}\|g_\mathrm{task}\|}{\operatorname{median}\|g_3\|+\epsilon}.$$

- Mức chính $r=0.01,0.05,0.1$ (chọn 0.05 trước nếu chưa có bằng chứng); một mức **matched với BC gốc** để so geometry/metric. Tính một lần bằng data train-only, freeze coefficient trong run; log actual ratio throughout, không dynamically normalize mỗi step ở ablation chính.
- Clamp theo stability đã đăng ký trước, log khi clamp; nếu gradient vanishing thì không chia để tạo coefficient cực lớn. Không lấy norm raw của KD từ một epoch rồi nhân tùy ý. Tái calibrate cho mỗi metric/loss để match với cùng reference; paired controls phải cùng calibration procedure.
- Gate dừng nếu NaN/Inf, loss/grad không hữu hạn, BC/CEloss conflict kéo dài kèm tụt train/val rõ. Một probe ngắn không đủ kết luận accuracy cuối.

## 4. Phase N2 — trực tiếp cải thiện Loss3 (ưu tiên cao nhất)

**Base:** N-B2 (E4), giữ CE/KD cố định. N1 quyết định candidate. Chỉ dùng F1b để transfer sau khi chứng minh standalone.

### 4.1. N2.1 — BC có thật sự học quan hệ?

| ID | Loss | Biến đối chứng | Hypothesis |
|---|---|---|---|
| N2-0 | CE+KD, BC=0 | N-B1 | BC gốc có contribution vượt noise? |
| N2-1 | BC legacy aligned | N-B2 | control |
| N2-2 | BC legacy permuted | Teacher $G_t$ → $P G_tP^\top$ chỉ trong BC; CE/KD giữ target đúng | Nếu aligned không tốt hơn permutation matched-gradient, chưa có bằng chứng benefit từ quan hệ đúng |
| N2-3 | Row-L2 | $\operatorname{mean}_i\|d_i\|_2$, scale theo N1c, legacy geometry | Mahalanobis có tốt hơn L2 khi gradient tương đương? |

Shuffle dùng một permutation nontrivial và RNG riêng mỗi batch; log fraction thay đổi relation. Giữ phân phối entries, diagonal, đối xứng, PSD và spectrum target Gram; không shuffle từng element. Có thể thêm variant permutation trong same label/view để bảo toàn nhóm semantic nếu N2-2 khác rõ. So cả fixed legacy coefficient và matched weighted grad trên probe; training chọn matched dose đã khóa. **J2 cũ không phải control này.**

### 4.2. N2.2 — Centered Gram (shift-invariant)

$$\tilde z_i=z_i-\operatorname{mean}_c(z_{ic}),\quad
u_i=\tilde z_i/(\|\tilde z_i\|_2+\epsilon),\quad G=UU^\top.$$

- [ ] N2-4: centered Gram + cùng metric N2-1, giữ KL raw, không bật `LOGIT_STD`. Match coefficient với N2-1.
- [ ] N2-5: centered Gram + row-L2 so N2-3. Chỉ chạy nếu N1b có shift effect hoặc N2-4 khả quan.
- Giả thuyết: loại bỏ thành phần shift vô nghĩa với softmax, học relative class preference.
- Centering biến cosine thành Pearson correlation theo chiều class (khi không suy biến), **không** bảo toàn magnitude, nên có thể bỏ thông tin useful. Log mean/norm và kiểm nghiệm.
- Kiểm tra nếu logits gần centered sẵn thì thay đổi hầu như không đáng kể → skip full run.

### 4.3. N2.3 — Adaptive covariance (không lặp I1)

Dùng raw geometry trước, rồi centered nếu N2-4/5 tốt. Giữ q cố định khi so metric. Mỗi variant match gradient dose với row-L2/legacy.

| ID | Metric $M$ | Mục đích |
|---|---|---|
| N2-6 | $\Sigma_D+(\kappa\operatorname{tr}\Sigma_D/B+\epsilon)I$ | Adaptive Tikhonov theo scale residual |
| N2-7 | N2-6 nhưng covariance **và adaptive tik** detached | Đo tác động backward metric |
| N2-8 | $(1-\rho)\Sigma_D+\rho(\operatorname{tr}\Sigma_D/B)I+\epsilon I$ (detached trước) | Shrinkage, giảm sensitivity |
| N2-9 | $\Sigma_t+(\kappa\operatorname{tr}\Sigma_t/B+\epsilon)I$, $\Sigma_t=\operatorname{Cov}(G_t^\top)$ trên cùng scale q | Fixed teacher metric trong batch, không tự chuẩn hóa theo residual |

- [ ] N2-6 sweep $\kappa=0.1,1,10$ chỉ trên probe; floor $\epsilon$ theo dtype/scale (đăng ký, log); nếu trace→0 dùng floor hữu hạn. Nếu adaptive lambda cũng phụ thuộc D và không detach, gần scale-invariant khi floor nhỏ; gradient có thể mất độ nhạy với scale. So N2-7 forward-identical, backward khác. Không dùng adaptive để tự tăng loss weight.
- [ ] N2-8 probe $\rho=0.1,0.5,0.9$. $\rho\to1$ là gần isotropic; nếu tốt hơn full covariance, thesis có thể tập trung vào ổn định metric.
- [ ] N2-9 covariance teacher là cấu trúc teacher chứ không phải noise estimator; log eigen spectrum để tránh overwhitening. Nếu center raw thay đổi thì phải xây metric từ đúng geometry.
- [ ] Ưu tiên N2-6 vs N2-7 vs N2-3 trong probe; đưa tối đa **1 metric** vào 300ep đầu tiên. Không full grid. Nếu có cải thiện, N2-10 = centered + metric winner, đối chứng factorial raw/centered × legacy/winner. Nếu không, kết luận metric không giúp tại dose tested; chuyển N4.

## 5. Phase N3 — chọn và tổ chức quan hệ (conditional)

### 5.1. N3.1 — Reliability-aware relations

H1 đã thử trọng số bên trong D, khiến Cov(D) cũng thay đổi. Điểm mới: reliability weight **ngoài metric** trước, không đồng thời đổi covariance.

$$r_i=\epsilon_r+(1-\epsilon_r)p_t(y_i\mid x_i),\quad
W_{ij}=r_i r_j,\quad
L_W=\frac{\sum_{i<j} W_{ij}(G^s_{ij}-G^t_{ij})^2}{\sum_{i<j} W_{ij}+\epsilon}.$$

- [ ] N3-1: W uniform; L2 pair-MSE control; N3-2: soft ground-truth confidence W; N3-3: binary correctness r_wrong=0.5 (H1-inspired, **không** nhân vào covariance).
- [ ] N3-4: shuffle r trong từng view giữ distribution; đối chứng reliability information vs weight heterogeneity. Optional W from teacher margin/entropy, không dùng label nếu muốn tách true reliability vs difficulty.
- [ ] Log group-wise performance/grad; floor $\epsilon_r$ giữ dark knowledge của teacher sai, không xóa toàn bộ, kiểm guard sum(weights)=0. Do N3-1/2 khác row-L2, cần matched pair-MSE control. Nếu soft W có gain mới thử covariance row-metric x weighted anchor average (giữ M chung, không claim tương đương W elementwise).
- **Gate:** không chạy hết H1/H2-style nếu cùng gradient negligible hoặc no directional signal.

### 5.2. N3.2 — Decoupled inter-/intra-class & hard neighbor

$$L_\mathrm{intra}=\operatorname{mean}_{i<j:y_i=y_j}D_{ij}^2,\qquad
L_\mathrm{inter}=\operatorname{mean}_{i<j:y_i\ne y_j}D_{ij}^2.$$

- [ ] N3-5: uniform pair-MSE (N3-1 reused).
- [ ] N3-6: $L=\alpha L_\mathrm{intra}+(1-\alpha)L_\mathrm{inter}$ với $\alpha=0.25$ hoặc 0.5 (probe), group rỗng: renormalize hệ số nhóm còn lại. Đây là ablation của group balance, không gọi là DKD mới.
- [ ] N3-7: tách inter thành near/hard (teacher top-k neighbor, k=8 hoặc 16) và far; tính normalized group mean, đảm bảo cặp không double-count; ưu tiên near chỉ sau khi N1b cho thấy tín hiệu. Teacher mask detached.
- [ ] N3-8 optional: balanced batch sampling P×K (ví dụ 16 class×4 ảnh, B=64), có CE+KD no-BC sampling control riêng vì thay sampling làm đổi toàn bộ optimization. Không trộn ngay với N3-6.
- **Gate:** chỉ 1 ứng viên N3 vào full train nếu có cơ chế thuyết phục, không cộng reliability+decouple ngay.

## 6. Phase N4 — thử Loss4 (kiến thức bổ sung hoặc mục tiêu khác)

Dùng N-B1 (CE+KD) và N-B2 (CE+KD+BC) làm hai control. Khi thêm Loss4, giữ đúng phần loss trước; sau đó factorial BC off/on × Loss4 off/on để xác định có cộng hưởng hay redundant. $L_\mathrm{total}=L_{CE}+L_{KD}+w_3 L_3+w_4 L_4$. Scale $w_4$ tương tự N1c theo actual task gradient (probe r=0.01/0.05/0.1).

### 6.1. N4.1 — Class-wise correlation (baseline rẻ)

Input $Z\in\mathbb R^{B\times C}$, center/normalize từng **cột theo batch**, $V_{:c}=(Z_{:c}-\bar Z_{:c})/(\|Z_{:c}-\bar Z_{:c}\|+\epsilon)$.

$$H=V^\top V\in\mathbb R^{C\times C},\quad L_4=\operatorname{mean}_{c\ne d}(H^s_{cd}-H^t_{cd})^2.$$

- [ ] N4-1: class-correlation loss; so matched row/instance relation. Optional raw $U^\top U$ (uncentered second moment, không gọi là Pearson) ở probe.
- B=64<C=100 → unstable rank và absent class; log spectrum, per-class variance, exclude/handle constant columns, dùng offdiag. Liên quan DIST/MLKD; **novelty thấp**, chủ yếu baseline.

### 6.2. N4.2 — Global semantic anchors / prototype bank (ưu tiên)

Mỗi class $c$ tạo teacher prototype trên **training split** (clean/weak deterministic views, không val/test):
$$p_c=\operatorname{normalize}\left(\frac{1}{N_c}\sum_{i:y_i=c} u^t_i\right),\quad
R_m=U_mP_t^\top\in\mathbb R^{B\times C}.$$

$$L_4=\operatorname{mean}_{i,c}(R^s_{ic}-R^t_{ic})^2.$$

- [ ] N4-2: 1 prototype/class, centered normalized logits cho teacher/student/anchors; frozen shared teacher references, precompute một lần (100×100 FP32 ≈39 KiB).
- [ ] N4-3: same-label/class-ID permuted **target only**, hoặc random normalized fixed anchors with same count; so matched geometry/gradient; không đồng thời permute cả student & teacher columns (chỉ đổi thứ tự, loss y hệt). Random anchors là control cho projection/metric vs semantic anchors.
- [ ] N4-4: multiple prototypes/class (K=2–4, k-means chỉ train teacher logits); log class occupancy and similarity; chỉ thử khi single prototype không đủ biểu diễn multi-modal.
- [ ] N4-5 research extension: residual $D_R=R_s-R_t$, index class/prototype cố định nên có thể EMA detached covariance giữa batch (momentum 0.95/0.99; init isotropic, update **sau** current batch loss để tránh feedback, shrinkage/floor). Khác BC với random batch index; không EMA Cov(D) raw qua batch khi index ảnh thay đổi. Compare L2 vs EMA-whitening ở matched dose.
- **Novelty candidate:** fixed semantic-anchor geometry + stable covariance across batches. Prior art prototype/cross-batch KD cần đọc kỹ trước claim.

### 6.3. N4.3 — Transformation Response / Relational Dynamics (ưu tiên nếu đủ GPU)

**Không phải CV1:** giữ CE & KL cùng-view, không thay logits teacher trên strong bằng weak. Hai view cùng ID, lấy từ train-only. Dùng cùng crop/flip trước khi tạo weak/strong để isolate strong transform (hoặc quy định independent crop rõ ràng; cả control giống nhau).

Let $z^w,z^s$ = logits weak/strong (ký hiệu model T/S độc lập với view); $\widetilde z$ centered logits.

$$\Delta z_m=\widetilde z_m^s-\widetilde z_m^w,\qquad
L_\Delta=\operatorname{mean}(\Delta z_S-\Delta z_T)^2.$$

$$\Delta G_m=G_m^s-G_m^w,\qquad
L_\mathrm{dyn}=\operatorname{mean}_{i<j}(\Delta G^S_{ij}-\Delta G^T_{ij})^2.$$

- [ ] N4-6 paired-view baseline: batch gồm K ID × 2 views (K=32 nếu physical batch 64); một student/teacher forward trên concatenated views, CE/KD trên cả 64 sample, BC trên toàn 64 như control. So cùng số augmented images/epoch và optimizer steps (45k×2); pairing thay đổi composition → phải có **paired no-Loss4** control. Log BN behavior. Fixed order mapping: weak i ↔ strong i. Probe trên cùng checkpoint trước.
- [ ] N4-7: + logit delta $L_\Delta$. N4-8: + Gram delta $L_\mathrm{dyn}$ trên K×K paired submatrices. Chọn 1 ưu tiên (N4-8 liên hệ SKD hơn); tune coefficient nhẹ. Log Δ norms, pair change direction, teacher correct weak/strong, saturation, gradient angle. Delta equal zero khi matching perfect ở hai view; đây là coupling/inductive bias, không độc lập lý thuyết.
- [ ] N4-9: permutation control của teacher delta chỉ trong Loss4 (permute teacher sample ids trong both view-derived delta; không đổi KD/BC); compare true pairing, same distribution and actual grad scale. Direct teacher strong↔weak target replacement CV1 không lặp.
- [ ] Optional N4-10: cross-view Gram $G^{ws}_m=U_m^w(U_m^s)^\top$ (K×K, không nhất thiết symmetric); học weak→strong relational alignment. So delta vs cross-Gram riêng, không stack ngay.
- Teacher có thể sai strong do thông tin ảnh không đủ, nhưng response có thể chứa useful ambiguity. Không ép mọi ảnh phải invariant. Với paired loader 64 total images giữ forward volume gần baseline; memory/runtime vẫn cần benchmark. Nếu dùng 64 ID×2 views phải có matched compute/batch control, không so thẳng với B=64.

### 6.4. N4.4 — Feature-level fallback (nguồn tín hiệu thật sự khác logits)

- [ ] N4-11: Attention Transfer (AT) từ feature maps stage tương ứng: $A(F)=\operatorname{normalize}(\operatorname{vec}(\sum_c F_c^2))$, match L2 teacher/student; resize map nếu cần. Reuse implementation [Distiller/AT.py](../../Distiller/AT.py) và kiểm layer shapes. Hoặc RKD trên penultimate features ([Distiller/RKD.py](../../Distiller/RKD.py)) để match geometry ở latent space thay vì logit space.
- Đối chứng CE+KD+AT vs CE+KD+BC+AT, matched gradient. Không train projector/extra networks trừ khi cần. AT/RKD đã là phương pháp có sẵn, không phải novel loss; là reference cho giá trị của nguồn feature.

## 7. Experiment matrix và thứ tự thực thi (nested backlog)

| Stage | Run tối thiểu | Kỳ vọng deliverable | Gate / budget dự kiến |
|---|---|---|---|
| P0 | N0, N1 (không full train mới nếu checkpoint sẵn) | diagnostics.csv, spectrum/grad plots, unit test | 0–2 GPU giờ tùy checkpoint |
| P1 | N-B1, N-B2; N2-2, N2-3 (probe trước) | baseline mới, semantic vs scaling | 2 baseline + tối đa 2 full candidates |
| P2 | N2-4, N2-6/7/8/9 (probe); chọn 1 winner | shift-invariance / covariance mechanism | tối đa 1–2 full run; không full grid |
| P3 | N3-1/2/4 hoặc N3-5/6 | reliability/group importance | conditional, tối đa 1 full candidate nếu evidence |
| P4 | N4-1, N4-2, N4-6/8, N4-11 (probe) | tối đa 1 Loss4 winner & matched control | prototype trước, dynamics sau; paired run cần control riêng |
| P5 | winner factorial + 3 paired seeds, F1b, R110→R32 | mean±std, ablation, runtime & comparison | chỉ mở rộng sau gate; tùy quota thực tế |

- [ ] P0: unit tests → diagnose spectrum → group & weighted gradients → chốt metric/dose. Viết quyết định ngắn trước P1.
- [ ] P1: chạy N-B1 và N-B2 seed 2022 (split mới); sau đó aligned vs permuted và row-L2. Dùng probe 50–80 ep lịch matched để loại bất ổn; chỉ full run candidate nổi bật. Nếu BC aligned ~ permuted và ~ no-BC, ưu tiên **thay** Loss3 thay vì stack.
- [ ] P2: centered + adaptive metric phân tách; không chạy lại I1. Chọn một candidate.
  - [ ] Nếu ≥0.3 pp val và final/TB10 cùng chiều → chạy seed 2021 rồi 2023.
  - [ ] Nếu chỉ best tăng nhưng final/TB10 giảm hoặc gap <0.2 pp → inconclusive, không claim; có thể một seed bổ sung nếu mechanism rõ.
  - [ ] Nếu giảm ≥0.3 pp ở val/final và gradient conflict/underfit → dừng hướng đó ở dose này, không sweep vô hạn.
- [ ] P3: reliability/decoupled chỉ khi P0 group analysis hỗ trợ; nếu không chuyển P4.
- [ ] P4: anchor bank trước (ít GPU), sau đó paired dynamics nếu còn budget; class-wise/AT là rẻ baseline. Khi BC mới không thắng, thử Loss4 thay BC trước. Khi winner rõ, làm 2×2 (BC off/on × Loss4 off/on, chung setup) để tách contribution.
- [ ] P5: chốt recipe và seed list; 3 paired seeds trên R56→R20, mean/std + paired differences, CI bootstrap theo seed (n nhỏ, không overclaim). Nếu hiệu ứng ổn định, matched controls/candidate trên R110→R32 tối thiểu 3 seed; thêm CIFAR architecture khác nếu cần. So với F1b/E4/DKD matched; chốt hyperparameter trước official test. Báo cáo test final/best-val-selected checkpoint; nếu train full 50k sau validation thì epoch/checkpoint rule cũng phải cố định trước khi mở test.
- [ ] P6: đọc literature liên quan, viết method/limitations/negative results. Không gọi một ý tưởng là novel trước prior-art search.

**Ngân sách ước tính** (dựa runtime log cũ, không phải quota hiện tại): R56→R20 ~4.8–5.4 GPU giờ / 300ep; R110→R32 ~6.4–6.5h; split 45k có thể thấp hơn, đo lại smoke. Probe ~0.8–1.5h/50–80ep; 3–4 full run đầu + 2 probe ~16–25 GPU giờ. Full P1–P5 có thể vượt 30h nhiều lần; ưu tiên trong quota còn lại và không tự chạy tất cả. Mỗi candidate mới cần baseline cùng seed/split/config; không dùng kết quả 2026-11 full-train để thay baseline val. Nếu quota chỉ còn 5h, làm P0 và probe trước, không nộp full run không đủ quota.

## 8. Logging & báo cáo

### 8.1. Required artifacts mỗi experiment

- experiment markdown riêng `kaggle/experiments/YYYY-MM-DD_<ID>_<slug>.md`, notebook + kernel metadata, source commit, exact env, seed/split IDs+hash, teacher SHA, dataset version, GPU/Docker, time & peak memory.
- `history.csv`: epoch, LR, train top1/CE/KD/BC/L4 weighted+raw, val top1/top5/CE/NLL, actual weighted grad norms and cosines; eigen/trace/condition, raw Gram vs centered diffs, teacher/neighbor reliability + group count/MAE, batch and view stats; runtime.
- `diagnostics.csv`: checkpoint, batch/seed, group/metric/config, norm ratio and cosine and spectrum quantiles; `summary.json`: config, best val epoch, val best/final/TB10, test once after lock, failed-run reason, checkpoint hash; best-val/last checkpoint, optimizer/scheduler RNG state when resumable.
- L4-specific logs: class column variance; prototype occupancy/anchor distribution; paired view ID alignment & Δ norm; feature shapes.

### 8.2. Result ledger (điền sau, không điền giả)

| ID | Status | Seed | Split hash | BC/L4 variant | Dose | Best val | Final val | TB10 val | Δ vs paired control (pp) | GPU h | Decision/link |
|---|---|---:|---|---|---:|---:|---:|---:|---:|---:|---|
| N0/N1 | COMPLETE | 2022 | 66ace2af | E4 best/last diagnostics | legacy vs row-L2 | — | — | — | — | 0.0292 | [P0](2026-12-19_p0.md) |
| N-B1 | COMPLETE | 2022 | 66ace2af | BC off | 0 | 73.94 | 73.60 | 73.610 | ref | 5.341 | [report](2026-12-19_nb1_nb2.md) |
| N-B2 | COMPLETE | 2022 | 66ace2af | legacy | 0.5 | 74.40 | 74.18 | 74.182 | +0.46 | 5.339 | P1 |
| N2-0 | COMPLETE | 2022 | 66ace2af | probe off | 0 | 71.28 | 71.16 | 71.016 | ref | 1.05 | [protocol](2026-12-19_n2_probes.md) |
| N2-1 | COMPLETE | 2022 | 66ace2af | probe aligned | 0.5 | 71.98 | 71.38 | 71.536 | +0.70 vs off | 1.11 | control |
| N2-2 | COMPLETE | 2022 | 66ace2af | shuffled Gram | 0.49209 | 71.56 | 71.44 | 71.102 | -0.42 vs aligned | 1.056 | — |
| N2-3 | COMPLETE | 2022 | 66ace2af | row-L2 | 1.58099 | 70.92 | 70.36 | 70.564 | -1.06 vs aligned | 0.927 | — |
| N2-4 | COMPLETE | 2022 | 66ace2af | centered Gram | 0.49212338 | 71.20 | 71.16 | 71.014 | -0.78 | 0.885 | — |
| N2-6 | COMPLETE | 2022 | 66ace2af | adaptive | 0.0022862054 | 71.30 | 71.30 | 70.962 | -0.68 | 0.890 | [P2](2026-12-19_p2.md) |
| N2-7 | COMPLETE | 2022 | 66ace2af | detached | 0.0026881314 | 71.34 | 71.20 | 71.030 | -0.64 | 0.917 | [P2](2026-12-19_p2.md) |
| N2-8a | COMPLETE | 2022 | 66ace2af | rho 0.1 | 0.00094070553 | 71.64 | 71.42 | 71.392 | -0.34 | 0.906 | [protocol](2026-12-19_p2_metrics.md) |
| N2-8b | COMPLETE | 2022 | 66ace2af | rho 0.9 | 0.0026157040 | 71.88 | 71.88 | 71.466 | -0.10 | 0.906 | [protocol](2026-12-19_p2_metrics.md) |
| N2-9 | COMPLETE | 2022 | 66ace2af | teacher covariance | 0.0058886448 | 71.60 | 71.24 | 71.314 | -0.38 | 0.923 | [protocol](2026-12-19_p2_metrics.md) |
| N3-1 | COMPLETE | 2022 | 66ace2af | uniform | 0.37392135 | 71.50 | 71.50 | 71.220 | ref | 0.934 | [protocol](2026-12-19_p3.md) |
| N3-2 | COMPLETE | 2022 | 66ace2af | soft reliability | 0.39486289 | 71.28 | 70.86 | 71.030 | -0.22 | 0.919 | [protocol](2026-12-19_p3.md) |
| N3-4 | COMPLETE | 2022 | 66ace2af | within-view shuffle | 0.34510058 | 71.12 | 71.08 | 70.910 | -0.38 | 0.932 | [protocol](2026-12-19_p3.md) |
| N3-6a | COMPLETE | 2022 | 66ace2af | alpha 0.25 | 0.23554170 | 71.56 | 71.56 | 71.280 | +0.06 | 0.908 | [protocol](2026-12-20_n36.md) |
| N3-6b | COMPLETE | 2022 | 66ace2af | alpha 0.5 | 0.14323742 | 71.44 | 70.96 | 71.276 | -0.06 | 0.933 | [protocol](2026-12-20_n36.md) |
| N3-7 | COMPLETE | 2022 | 66ace2af | inter top-8 | 0.28627739 | 71.26 | 71.26 | 70.992 | -0.24 | 0.922 | [protocol](2026-12-20_n37.md) |
| N4-2 | COMPLETE | 2022 | 66ace2af | prototype | 0.56782444 | 71.42 | 71.34 | 71.180 | -0.56 | 1.093 | [protocol](2026-12-20_anchors.md) |
| N4-3 | COMPLETE | 2022 | 66ace2af | random anchors | 1.52005146 | 71.14 | 70.70 | 70.686 | -0.84 | 1.080 | control |
| N4-1 | COMPLETE | 2022 | 66ace2af | class correlation | 0.03376883 | 71.66 | 71.56 | 71.492 | -0.32 | 1.106 | baseline |
| N4-6 | COMPLETE | 2022 | 66ace2af | paired | 0 | 70.80 | 70.60 | 70.516 | -1.18 | 1.081 | [protocol](2026-12-20_dynamics.md) |
| N4-8 | COMPLETE | 2022 | 66ace2af | delta Gram | 2.74396806 | 71.10 | 70.64 | 70.648 | -0.88 | 1.057 | [protocol](2026-12-20_dynamics.md) |
| N4-9 | COMPLETE | 2022 | 66ace2af | permuted delta | 1.83396514 | 70.20 | 69.80 | 69.806 | -1.78 | 1.112 | [protocol](2026-12-20_dynamics.md) |
| N4-11a | COMPLETE | 2022 | 66ace2af | AT BC=0 | 3.14078368 | 71.68 | 71.68 | 71.460 | -0.30 | 1.091 | [protocol](2026-12-21_at.md) |
| N4-11b | COMPLETE | 2022 | 66ace2af | AT BC=0.5 | 3.14078368 | 71.60 | 71.32 | 71.194 | -0.38 | 1.113 | [protocol](2026-12-21_at.md) |

Status enum: TODO, DIAGNOSTIC, READY, RUNNING, COMPLETE, FAILED, CANCELED, SKIPPED. Record failed and skipped configs, do not erase negative outcomes. Compare on paired seeds with same metric; report pp not relative percent. Historical best test table stays as context only.

## 9. Paper direction và related work checklist

- **A (Loss3):** Shift-invariant & adaptive/teacher-driven covariance directional distillation. Strong only if metric/geometry changes improve at matched dose and outlast L2/permuted controls.
- **B (Loss4):** Global semantic anchor distillation with stable covariance, or Relational Dynamics Distillation; prefer empirical mechanism and cost over adding many losses.
- **C (negative/mechanistic):** show when SKD degenerates to L2, whether aligned relations outperform a shuffle control, when a strong relational gradient harms student (limitations, avoid overclaim across architecture).
- Related reading: [CVPR 2026 SKD paper](https://openaccess.thecvf.com/content/CVPR2026/papers/Jeong_Streamlined_Knowledge_Distillation_CVPR_2026_paper.pdf), [official code](https://github.com/HyunJunSik/Streamlined_Knowledge_Distillation), [Logit Standardization CVPR 2024](https://openaccess.thecvf.com/content/CVPR2024/html/Sun_Logit_Standardization_in_Knowledge_Distillation_CVPR_2024_paper.html), [DKD](https://arxiv.org/abs/2203.08679), [mdistiller](https://github.com/megvii-research/mdistiller); repo [relational/feature literature notes](../../research_notes/Loss%20KD%20CIFAR100%20ResNet20/relational_feature.md). Check DIST, MLKD, RKD, AT, correlation-based KD, cross-batch and prototype KD, consistent teacher/student function matching & Jacobian KD. Map each candidate to existing work before novelty claim; repo notes are not a substitute for reading primary papers.

2026-12-21 · P4 closed. No candidate cleared the P5 gate. Retain legacy BC. [Final review](2026-12-21_at.md).
