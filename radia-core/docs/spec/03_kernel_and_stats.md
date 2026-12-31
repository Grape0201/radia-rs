# 03. 点減衰核法カーネル・ビルドアップ材質選択・統計集約仕様

- **対象コード**: [kernel/mod.rs](../../src/kernel/mod.rs), [kernel/buildup_select.rs](../../src/kernel/buildup_select.rs), [kernel/eval.rs](../../src/kernel/eval.rs), [stats.rs](../../src/stats.rs)
- **Lean 4 形式化難易度**:
  - 状態機械・世代スタンプ・モノイド則（`T-KRN-01`, `T-KRN-02`, `T-KRN-04`, `T-KRN-06`, `T-KRN-07`）: **★☆☆（Mathlib 不要、または順序体公理のみ）**
  - 実数線形性・スケール不変性（`T-KRN-03`, `T-KRN-05`）: **★☆☆（線形順序体 / `ℝ` の基本性質のみ）**

---

## 1. データ型と定数

### 1.1 定数

| 定数 | 値 | 意味 |
|---|---|---|
| `NONE_MAT` | `u32::MAX` | ビルドアップ材質配列における真空（`None`）の番兵 |
| `BATCH_SIZE` | `64` | 1 バッチの最大レイ数（[02_ray_segmentation.md](./02_ray_segmentation.md)） |

### 1.2 型定義（Lean 4 対応）

```text
-- 材質インデックス（None = 真空）
abbrev MatOpt := Option Nat

-- レイ上のセグメント列（線源 t=0 → 検出点 t=1 の順）
abbrev SegmentList := List (MatOpt × ℝ)

structure LastTwoBlocks where
  lastMat : MatOpt
  lastLen : ℝ
  prevMat : MatOpt
  prevLen : ℝ

structure GenTable (M : Nat) where
  curGen  : UInt32
  matGen  : Vector UInt32 M
  matLen  : Vector (Vector ℝ 64) M
  touched : List (Fin M)

structure SegStatsR where
  segments : Nat
  physSum  : ℝ
  physMin  : Option ℝ   -- 実装では None を +∞ で表現
  physMax  : Option ℝ   -- 実装では None を -∞ で表現
```

---

## 2. 前提条件（Preconditions）と表現不変条件（Invariants）

### 2.1 API 呼び出しの前提条件

1. **`P-KRN-01`（エネルギー群数の一致）**:
   $$\text{conversion\_factors.len}() = \text{intensity\_by\_group.len}() = \text{physics.num\_groups}()$$
   （`with_prefactors` にて実行時 `assert_eq!` で強制。）
2. **`P-KRN-02`（材質 ID の範囲）**:
   `World` 内の全セルについて
   $$\text{cell.material\_id} < \text{physics.num\_materials}() < \text{u32::MAX}$$
3. **`P-KRN-03`（非負・有限値前提）**:
   - すべての $\mu_{m,g} \ge 0$、すべてのセグメント長 $\Delta s \ge 0$、すべての有効レイ長 $\|\mathbf{v}\| > 0$。
   - `prefactors[ig]` および各材質の $B_{m,g}(0)$ は有限値（パディングレーンの `0.0 * finite == 0.0` で `NaN` を防ぐため）。

### 2.2 内部データ構造の表現不変条件

4. **`Inv-LastTwo`（`LastTwoBlocks` の不変条件）**:
   - `last_mat == NONE_MAT` $\Rightarrow$ `prev_mat == NONE_MAT`
   - `prev_mat != NONE_MAT` $\Rightarrow$ `prev_mat != last_mat`
5. **`Inv-Gen`（世代スタンプの不変条件）**:
   - `begin_batch()` 直後：`cur_gen >= 1`、`touched_mats = []`、かつすべての $m$ について `mat_gen[m] != cur_gen`。
   - バッチ実行中：`m ∈ touched_mats ⇔ mat_gen[m] == cur_gen`、かつ `touched_mats` に重複要素が存在しない。
6. **`Inv-Stats`（統計量アキュムレータの不変条件）**:
   - `SegStats`: `segments == 0` $\Rightarrow$ `phys_sum == 0.0 ∧ phys_min == +∞ ∧ phys_max == -∞`。
   - `SegStats`: `segments > 0` $\Rightarrow$ `phys_min <= phys_max` かつ両者とも非 NaN。
   - `EnergyGroupStats`: `count == 0` / `count > 0` について各 `sum / min / max` で同様。

---

## 3. 参照仕様（Reference Semantics）

### 3.1 連続材質ブロック圧縮と多層ビルドアップ材質選択

セグメント列 $S = [(m_0, \ell_0), \dots, (m_{r-1}, \ell_{r-1})]$ から：

1. **真空除外**: $m_j = \text{None}$ のセグメントを取り除く。
2. **隣接同一材質の結合 (`compressBlocks`)**:
   真空除外後に同じ材質 $m$ が連続している区間を 1 つのブロック $(m, \sum \ell)$ に合算する。
   （結果のブロック列 $[(b_0, L_0), \dots, (b_{q-1}, L_{q-1})]$ は隣接する $b_i \neq b_{i+1}$ を満たす。）
3. **末尾 2 ブロック比較 (`selectBuildupSpec`)**:
   - $q = 0$: `None`（真空、$B = 1$）
   - $q = 1$: `Some b_0`
   - $q \ge 2$: 末尾（検出点側）$(m_{\text{last}}, L_{\text{last}}) = (b_{q-1}, L_{q-1})$ とその直前 $(m_{\text{prev}}, L_{\text{prev}}) = (b_{q-2}, L_{q-2})$ に対し、エネルギー群 $g$ での光学的厚さを比較する：
     $$m^*(g) = \begin{cases} m_{\text{prev}} & \text{if } \mu_{m_{\text{prev}}, g} \cdot L_{\text{prev}} > \mu_{m_{\text{last}}, g} \cdot L_{\text{last}} \\ m_{\text{last}} & \text{otherwise（同値は検出点側 } m_{\text{last}} \text{ 優先）} \end{cases}$$

### 3.2 点減衰核法の基本式

有効レイ集合 $\mathcal{V} = \{k \mid \|\mathbf{d} - \mathbf{o}_k\|^2 \ge \text{EPSILON2}\}$ の各線源 $k \in \mathcal{V}$ について：

- 幾何減衰因子: $G_k = \dfrac{I_k}{4\pi \|\mathbf{d} - \mathbf{o}_k\|^2}$
- 材質 $m$ の総通過長: $L_{k,m} = \sum_{(m', \ell) \in S_k,\, m' = \text{Some } m} \ell$
- 群 $g$ の総光学的厚さ: $\tau_{k,g} = \sum_{m=0}^{M-1} \mu_{m,g} L_{k,m}$
- 群 $g$ のビルドアップ係数: $B_{k,g} = \begin{cases} B_{m_k^*(g), g}(\tau_{k,g}) & (m_k^*(g) \neq \text{None}) \\ 1 & (m_k^*(g) = \text{None}) \end{cases}$
- 前係数: $P_g = C_g \cdot f_g$（`conversion_factors[g] * intensity_by_group[g]`）
- 総線量率:
  $$D = \sum_{k \in \mathcal{V}} G_k \sum_{g=0}^{G-1} P_g \, e^{-\tau_{k,g}} B_{k,g}$$

### 3.3 統計量集約仕様（`DetectorStats`）

- `segs[0]` = 真空（`None`）、`segs[m + 1]` = 材質 `m` の全セグメント物理長 $\Delta s$ の個数・和・最小・最大。
- `buildup_freq[0]` = 真空、`buildup_freq[m + 1]` = 材質 `m` がビルドアップ材質に選ばれた回数（全有効レイ × 全エネルギー群）。
- `groups[g]`: 各有効レイ $k \in \mathcal{V}$ の
  - `geo_att` $= G_k e^{-\tau_{k,g}}$
  - `buildup` $= B_{k,g}$
  - `geo_tot` $= G_k e^{-\tau_{k,g}} B_{k,g}$
  についての個数（$|\mathcal{V}|$）・和・最小・最大。

---

## 4. 実装モデル（Optimized Implementation）

### 4.1 ストリーミング状態機械 `LastTwoBlocks`

`compressBlocks` の全配列を持たず、末尾 2 ブロック `(last_mat, last_len, prev_mat, prev_len)` のみを $O(1)$ メモリで更新します（[buildup_select.rs](../../src/kernel/buildup_select.rs)）。

### 4.2 無次元 `dt` による遅延スケーリング（`!COLLECT_STATS`）

`COLLECT_STATS == false` の高速パスでは：
1. `trace_ray_fast_soa::<false>` は物理長 `dt * ray_len` ではなく無次元幅 `dt` をそのまま `mat_len` と `LastTwoBlocks` に積算します。
2. レイ走査後に `mat_len` のみを 8-wide SIMD で一括 `ray_len` 倍します。
3. `LastTwoBlocks` の `last_len`, `prev_len` は無次元 `dt` のまま保持し、$\mu_{\text{prev}} \cdot dt_{\text{prev}} > \mu_{\text{last}} \cdot dt_{\text{last}}$ で比較します（有効レイは `ray_len > 0` なので、両辺に正定数 `ray_len` を掛けた物理長比較と順序が一致します）。

### 4.3 世代スタンプ付き経路長バッファ（`KernelScratch::begin_batch`）

バッチ開始ごとに `cur_gen = cur_gen.wrapping_add(1)` とし、`cur_gen == 0` へラップアラウンドしたときのみ `mat_gen.fill(0); cur_gen = 1;` とリセットします。初めて触れた材質だけ `mat_len[m*64 .. (m+1)*64].fill(0.0)` を行い `touched_mats.push(m)` することで、未通過材質のゼロクリアを省略します。

### 4.4 バッチ評価の 3 分岐（`eval_batch_fast` / `eval_batch_with_stats`）

1. **`no_buildup` パス**（全材質・全群が `BuildupModel::Constant(1.0)`）: ビルドアップ評価を省略し `exp_neg_f32x8`（x86_64 AVX2+FMA 時は専用カーネル）で一括計算。
2. **`uniform_pair` パス**: バッチ内の全有効レイが同じ `(last_mat, prev_mat)` ペアを持つ場合、4-wide / 8-wide SIMD の比較マスク `u0 = (p0 > l0)` で `lm` / `pm` を分岐または `select` し、統計モードでは `m.count_ones()` で `buildup_freq` を一括加算。
   - **安全ガード**: 統計モード（`eval_batch_with_stats`）では `full_valid = all_valid && batch_len == BATCH_SIZE` のときのみ 8-wide パスへ入り、パディングレーンが `min`/`max`/`count`/`buildup_freq` に混入することを防ぎます。
3. **一般パス**: レイごとに `select_buildup_u32` を計算し、4 レーン連続で材質が一致すれば 4-wide SIMD、混在時はスカラフォールバック。

### 4.5 並列実行（`rayon`）

`calculate_dose_rate_with_stats_parallel` は `sources.par_chunks(chunk_size)` をスレッドローカルな `(dose_acc, DetectorStats)` に `fold` し、`DetectorStats::merge_from` で `reduce` します。

---

## 5. Lean 4 で証明すべき定理一覧

| 定理 ID | 命題（形式化対象） | 証明の道具（目安） |
|---|---|---|
| **`T-KRN-01`** | **`LastTwoBlocks` 状態機械の等価性**: 任意のセグメント列 $S$ に対して `LastTwoBlocks::push_material` を左から畳み込んだ結果 `(last, prev)` は、`Inv-LastTwo` を保ち、かつ `compressBlocks S` の末尾 2 要素と厳密に一致する。 | リスト帰納法（`append` / 末尾要素に関する帰納） |
| **`T-KRN-02`** | **ビルドアップ材質選択の境界性質**: `select_buildup_u32` は、空なら `NONE_MAT`、1 ブロックなら `last_mat`、同値（`prev_ot == last_ot`）なら `last_mat` を返す。 | 定義展開 + 場合分け（数行） |
| **`T-KRN-03`** | **無次元 `dt` 比較のスケール不変性**: 任意の正の実数 $L > 0$（`ray_len > 0`）と $\mu_p, \mu_l, dt_p, dt_l \in \mathbb{R}$ に対し、$\mu_p \cdot dt_p > \mu_l \cdot dt_l \iff \mu_p \cdot (dt_p \cdot L) > \mu_l \cdot (dt_l \cdot L)$。したがって `!COLLECT_STATS` の無次元 `LastTwoBlocks` による選択結果は物理長版と一致する。 | 順序体の乗法単調性（`mul_lt_mul_right`） |
| **`T-KRN-04`** | **世代スタンプ配列の正当性（ラップアラウンド含む）**: `KernelScratch::begin_batch` と `accumulate_mat_len` の任意の操作列に対し、`Inv-Gen` が常に保たれ、各バッチ終了時の論理経路長（`m ∈ touched_mats` なら `mat_len[m]`、そうでなければ `0`）は毎バッチ全要素ゼロ初期化した場合と完全に一致する。 | 帰納法 + `UInt32` ラップアラウンド場合分け |
| **`T-KRN-05`** | **`fill_ot_group` のアンロール等価性（実数モデル）**: `touched_mats` に重複がない前提（`Inv-Gen`）の下で、`touched_mats.len()` が `0, 1, 2, 3, ≥4` のいずれの分岐でも `ot_out[i] = Σ_{m ∈ touched_mats} μ_{m,g} · mat_len[m, i] = Σ_{m=0}^{M-1} μ_{m,g} · L_{i,m}`。 | 場合分け + `Finset` / `List.sum` 展開 |
| **`T-KRN-06`** | **`uniform_pair` / `no_buildup` / 4-wide 分岐の等価性**: 理想実数・完全評価器モデルにおいて、`eval_batch_fast` と `eval_batch_with_stats` の全分岐が参照仕様の総線量率 $D$、および `buildup_freq`・`groups` 統計量と一致する。 | 分岐ごとの場合分け + `popcount` と条件和の一致 |
| **`T-KRN-07`** | **統計量 `merge_from` の可換モノイド則（実数モデル）**: `Inv-Stats` を満たす任意の `SegStats`, `EnergyGroupStats`, `DetectorStats` に対し、`merge_from` は `Inv-Stats` を保存し、単位元（`Default`）・結合律・可換律を満たす。ゆえに `rayon` の `par_chunks` による任意のチャンク分割・リダクション木に対し結果が直列実行と一致する。 | 代数的証明（`Nat` 加算、`ℝ` 加算、`Option ℝ` 上の `min`/`max` モノイド） |

---

## 6. 検証スコープの境界・注意事項

1. **浮動小数点の結合誤差と並列実行**:
   - `f32` / `f64` 加算は厳密には結合律を満たさないため、直列実行（`calculate_dose_rate`）と並列実行（`calculate_dose_rate_parallel`）、および SIMD 水平和とスカラ参照実装（`reference_calculate_with_stats`）の間には丸めオーダー（相対 $10^{-5}$ 未満）の微小差が生じ得ます。
   - これは `test_kernel_and_stats_parity_with_scalar_reference` で全パス（GP / No-buildup × seq / par × fast / stats × 部分バッチ・無効レーン混在）を比較検証しています。
2. **無次元 `dt` 比較の浮動小数点タイ境界**:
   - `prev_ot` と `last_ot` がほぼ等しい（1 ULP 程度の差しかない）極端なケースでは、`ray_len` を掛けてから比較するか無次元 `dt` のまま比較するかで `f32` 丸めにより勝敗が反転する可能性があります。物理的には両ブロックの光学的厚さがほぼ等しい境界点に相当します。
3. **セルの `material_id` 境界チェック**:
   - `World::validate()` は `MaterialPhysicsTable` を参照しないため、`cell.material_id < physics.num_materials()` は現状 `calculate_dose_rate*` 呼び出し側の前提条件（`P-KRN-02`）として扱われます（`radia-input` 経由で構築する場合は名前解決時に保証されます）。
