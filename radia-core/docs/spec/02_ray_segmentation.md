# 02. プリミティブ交差区間・レイ分割（スイープライン）仕様

- **対象コード**: [primitive/mod.rs](../../src/primitive/mod.rs), [primitive/batch.rs](../../src/primitive/batch.rs), [primitive/sphere.rs](../../src/primitive/sphere.rs), [primitive/rpp.rs](../../src/primitive/rpp.rs), [primitive/cylinder.rs](../../src/primitive/cylinder.rs), [csg/sweep.rs](../../src/csg/sweep.rs)
- **Lean 4 形式化難易度**:
  - 離散部（イベント分類 `T-SEG-01`、ビットパック順序 `T-SEG-02`、ソーティングネットワーク `T-SEG-03`、配列境界 `T-SEG-04`、抽象スイープライン等価性 `T-SEG-05`）: **★☆☆（Mathlib 不要）**
  - 幾何部（AABB カリング・完全包含 `T-SEG-06`、円柱の代数的等価性・AABB 包含 `T-SEG-07`）: **★★☆（実数モデル・Mathlib 推奨）**

---

## 1. データ型と定数

### 1.1 定数

| 定数 | 値 | 意味 |
|---|---|---|
| `BATCH_SIZE` | `64` | 1 回の SIMD 処理で扱う最大レイ数 |
| `MAX_PRIMITIVES` | `64` | プリミティブ総数の上限（[01_csg.md](./01_csg.md)） |
| `MAX_SWEEP_EVENTS` | `128` (`2 * MAX_PRIMITIVES`) | 1 レイあたりの最大イベント数（各プリミティブにつき最大 enter 1 回＋exit 1 回） |
| `SEGMENT_MIN` | `EPSILON` (`1e-6`) | レイ始点側のイベント有効下限 |
| `SEGMENT_MAX` | `1.0 - EPSILON` | レイ終点側のイベント有効上限 |
| `T_EPSILON` | `1e-6` | 微小交差区間の除外・近接イベントマージ閾値 |
| `EPSILON2` | `1e-12` | 無効レイ（線源と検出点の距離二乗）の閾値 |

### 1.2 型定義（Lean 4 対応）

```text
structure Vec3R where x y z : ℝ

structure Ray where
  origin : Vec3R
  vector : Vec3R    -- detector - origin（r(t) = origin + t * vector, t ∈ [0, 1]）

inductive Primitive where
  | sphere   (center : Vec3R) (radius2 : ℝ)
  | rpp      (min max : Vec3R)
  | cylinder (center direction : Vec3R) (radius2 halfHeight : ℝ)

-- 凸プリミティブとの交差区間（空集合は none、非空は some (t0, t1) with t0 ≤ t1）
abbrev Interval := Option (ℝ × ℝ)

structure EventMasks where
  init  : BitVec 64
  enter : BitVec 64
  exit  : BitVec 64
```

---

## 2. 前提条件（Preconditions）と表現不変条件（Invariants）

1. **`P-SEG-01`（凸プリミティブのパラメータ妥当性）**:
   - `Sphere { center, radius2 }`: $\text{radius2} \ge 0$
   - `RectangularParallelPiped { min, max }`: $\text{min}.x \le \text{max}.x \land \text{min}.y \le \text{max}.y \land \text{min}.z \le \text{max}.z$
   - `FiniteCylinder { center, direction, radius2, half_height }`:
     $$\|\text{direction}\| = 1,\quad \text{radius2} \ge 0,\quad \text{half\_height} \ge 0$$
2. **`P-SEG-02`（レイバッチの有効性・パディング契約）**:
   - `RayBatch64::fill_from_sources` は `sources.len() <= BATCH_SIZE` を受け取り、各 $i < n$ に対して：
     - $\|\mathbf{v}_i\|^2 \ge \text{EPSILON2}$ のとき `valid[i] = true`、`inv_4pi_dist2[i] = I_i / (4\pi \|\mathbf{v}_i\|^2)`、`ray_len[i] = \|\mathbf{v}_i\|`。
     - $\|\mathbf{v}_i\|^2 < \text{EPSILON2}$ のとき `valid[i] = false`、`inv_4pi_dist2[i] = 0`、`ray_len[i] = 0`。
   - パディング領域 $i \in [n, \text{padded\_len\_8})$ は `valid[i] = false`、`inv_4pi_dist2[i] = 0.0`、かつ幾何計算で NaN/0 除算を起こさないダミー値（`v = (1,1,1)`）で埋める。
   - バンドル AABB $[\mathbf{b}_{\min}, \mathbf{b}_{\max}]$ は $\{\mathbf{d}\} \cup \{\mathbf{o}_i \mid 0 \le i < n\}$ の座標ごとの最小・最大であり、任意の有効レイ $i$ と $t \in [0, 1]$ について $\mathbf{r}_i(t) \in [\mathbf{b}_{\min}, \mathbf{b}_{\max}]$ を満たす（AABB の凸性による）。
3. **`P-SEG-03`（プリミティブ数上限）**:
   - `World::validate()` により $n_{\text{prims}} \le 64$。これにより全プリミティブ ID $p$ に対し `1u64 << p` が安全で、イベント総数も `MAX_SWEEP_EVENTS = 128` を超えない。

---

## 3. 参照仕様（Reference Semantics）

### 3.1 凸プリミティブの集合定義と交差区間

点 $\mathbf{p} \in \mathbb{R}^3$ がプリミティブ $p$ に属する条件（閉凸集合 $S_p$）：

- **球 (`Sphere`)**:
  $$\|\mathbf{p} - \mathbf{c}\|^2 \le r^2$$
- **軸平行直方体 (`RPP`)**:
  $$\text{min}.x \le p_x \le \text{max}.x \;\land\; \text{min}.y \le p_y \le \text{max}.y \;\land\; \text{min}.z \le p_z \le \text{max}.z$$
- **有限円柱 (`FiniteCylinder`)**:
  中心 $\mathbf{c}$、単位軸ベクトル $\mathbf{u}$ に対し $\mathbf{w} = \mathbf{p} - \mathbf{c}$、$\mathbf{w}_\perp = \mathbf{w} - (\mathbf{w}\cdot\mathbf{u})\mathbf{u}$ とおくと
  $$|\mathbf{w}\cdot\mathbf{u}| \le h \;\land\; \|\mathbf{w}_\perp\|^2 \le r^2$$
  （すなわち無限円柱と軸方向スラブの共通部分。$\mathbf{u}$ と $-\mathbf{u}$ の反転に対し完全に不変。）

いずれの $S_p$ も凸集合であるため、有効レイ $\mathbf{r}(t) = \mathbf{o} + t\mathbf{v}$ に対する交差集合
$$I_p = \{t \in \mathbb{R} \mid \mathbf{r}(t) \in S_p\}$$
は空集合または単一の閉区間 $[t_{0,p}, t_{1,p}]$（$t_{0,p} \le t_{1,p}$）になります。

### 3.2 理想的なレイ分割と中点評価参照仕様

レイ $[0, 1]$ 上の各点 $t$ のプリミティブ所属マスクを
$$\text{bit}(\text{mask}_{\text{spec}}(t), p) = \mathbb{1}[t \in I_p] \quad (0 \le p < n_{\text{prims}})$$
と定義します（$p \ge n_{\text{prims}}$ のビットは常に `0`）。

$[0, 1]$ 内に現れる全端点集合
$$T = \{0, 1\} \cup \bigcup_{p : I_p = [t_{0,p}, t_{1,p}]} (\{t_{0,p}, t_{1,p}\} \cap (0, 1))$$
を昇順に並べ $0 = \tau_0 < \tau_1 < \dots < \tau_m = 1$ とすると、各開区間 $(\tau_k, \tau_{k+1})$ 上では $\text{mask}_{\text{spec}}(t)$ が定数となり、中点 $t_{\text{mid}} = (\tau_k + \tau_{k+1})/2$ で評価した材質
$$m_k = \mathrm{evalCellsSpec}(\text{cells}, \text{mask}_{\text{spec}}(t_{\text{mid}}))$$
と長さ $\Delta s_k = (\tau_{k+1} - \tau_k) \|\mathbf{v}\|$ の列 $\{(m_k, \Delta s_k)\}_{k=0}^{m-1}$ が参照仕様です。
（実装のテスト用参照関数 `World::get_ray_segments_from_ranges` は、端点重複除去に `T_EPSILON` を入れたこの方式に対応します。）

---

## 4. 実装モデル（Optimized Implementation）

### 4.1 バンドル単位の AABB カリングと完全包含判定

- **分離軸カリング（`aabb_disjoint`）**:
  バンドル AABB $[\mathbf{b}_{\min}, \mathbf{b}_{\max}]$ とプリミティブ AABB $[\mathbf{p}_{\min}, \mathbf{p}_{\max}]$ がいずれかの軸で $\text{EPSILON}$ 以上離れていれば、バンドル内の全レイは当該プリミティブと交差しないためスキップします（`init = enter = exit = 0`）。
  - 球の AABB: $\mathbf{c} \pm (r, r, r)$
  - 円柱のタイト AABB: $\mathbf{c} \pm \left(h|u_x| + r\sqrt{1 - u_x^2},\; h|u_y| + r\sqrt{1 - u_y^2},\; h|u_z| + r\sqrt{1 - u_z^2}\right)$
- **完全包含判定（Sphere / RPP）**:
  - **Sphere**: バンドル AABB の 8 頂点のうち $\mathbf{c}$ から最遠点の距離二乗 $d_{\max}^2$ が $r^2(1 - 10^{-4}) - \text{EPSILON}$ 未満のとき、全有効レイの線分 $[0, 1]$ が球に完全包含されるため全レーンの `init` ビットのみ立ててスキップします。
  - **RPP**: バンドル AABB が各軸とも $\text{EPSILON}$ の余裕を持って RPP 内部に収まるとき、同様に `init` ビットのみ立ててスキップします。

### 4.2 交差区間からイベントビットマスクへの分類（`record_event_masks_4`）

各プリミティブ $p$・レイ $i$ の交差判定 `(hit, t0, t1)` から次を計算します：

```text
active := hit ∧ (t1 - t0 >= T_EPSILON) ∧ (t1 > SEGMENT_MIN) ∧ (t0 < SEGMENT_MAX)
init   := active ∧ (t0 <= SEGMENT_MIN)
enter  := active ∧ ¬init               -- すなわち active ∧ (t0 > SEGMENT_MIN)
exit   := active ∧ (t1 < SEGMENT_MAX)
```

これにより有効な交差区間は次の 4 パターンに排他分類されます（`active = false` は `(0,0,0)`）：

| `(init, enter, exit)` | 区間 $[t_0, t_1]$ の配置 | $[0, 1]$ 上でのビット $p$ の推移 |
|---|---|---|
| `(1, 0, 0)` | $t_0 \le s_{\min},\; t_1 \ge s_{\max}$ | 常に `1`（イベント 0 個） |
| `(1, 0, 1)` | $t_0 \le s_{\min},\; s_{\min} < t_1 < s_{\max}$ | `[0, t1)` で `1` → `t1` で XOR → `[t1, 1]` で `0` |
| `(0, 1, 0)` | $s_{\min} < t_0 < s_{\max},\; t_1 \ge s_{\max}$ | `[0, t0)` で `0` → `t0` で XOR → `[t0, 1]` で `1` |
| `(0, 1, 1)` | $s_{\min} < t_0 < t_1 < s_{\max}$ | `[0, t0)` で `0` → `t0` で `1` → `t1` で `0` |

### 4.3 イベントパッキングとソーティングネットワーク（`csg/sweep.rs`）

- **パッキング (`pack_event`)**:
  $$\text{pack}(t, p) = (\text{to\_bits}(t) \ll 8) \mathbin{|} p \quad (\text{as } \text{u64})$$
  `enter` / `exit` に載る $t$ は必ず $(s_{\min}, s_{\max}) \subset (0, 1)$ の正の有限 `f32` であるため、IEEE-754 ビット表現の符号なし整数順序が浮動小数点数順序と厳密に一致します。
- **ソート (`sort_events`)**:
  - `n_ev <= 1`: 何もしない
  - `n_ev == 2`: 1 比較交換 `(0,1)`
  - `n_ev == 3`: 3 比較交換 `(0,1), (1,2), (0,1)`
  - `n_ev == 4`: 5 比較交換 `(0,1), (2,3), (0,2), (1,3), (1,2)`
  - `5..=32`: 挿入ソート
  - `33..=128`: `slice::sort_unstable`

### 4.4 スイープライン走査（`trace_ray_fast_soa`）

初期状態 `mask = init_mask`, `prev_t = 0.0` からソート済みイベント列を走査します：

1. 先頭イベント時刻 `ev_t` について `ev_t - prev_t >= T_EPSILON` なら、区間 `[prev_t, ev_t]` の材質 `evaluator.eval_mask(mask, cache)` と長さ（`dt * ray_len` または無次元 `dt`）を `emit` し、`prev_t = ev_t` に更新。
2. `mask ^= 1 << p` でプリミティブ $p$ の所属ビットを反転。
3. 続くイベント `next_t` が `next_t - ev_t < T_EPSILON` を満たす限り、同一時刻イベントとしてまとめて `mask ^= 1 << next_p` を適用。
4. 全イベント終了後、`1.0 - prev_t >= T_EPSILON` なら末尾区間 `[prev_t, 1.0]` を `emit`。

---

## 5. Lean 4 で証明すべき定理一覧

| 定理 ID | 命題（形式化対象） | 証明の道具（目安） |
|---|---|---|
| **`T-SEG-01`** | **イベントビットマスク分類の健全性**: 任意の `(hit, t0, t1)` に対し `record_event_masks_4` が生成する `(init, enter, exit)` は次を満たす：<br>(a) `init && enter = false`（排他性）<br>(b) `exit = true → init = true ∨ enter = true`<br>(c) `enter = true → SEGMENT_MIN < t0 ∧ t0 < SEGMENT_MAX`<br>(d) `exit = true → SEGMENT_MIN < t1 ∧ t1 < SEGMENT_MAX`<br>(e) `enter = true ∧ exit = true → t1 - t0 ≥ T_EPSILON > 0` | ブール論理＋線形不等式（`omega` / 場合分け） |
| **`T-SEG-02`** | **イベントパッキングの単射性と順序保存**: $0 < t_1, t_2$（IEEE-754 正の有限 `f32` ビット列モデル）かつ $p_1, p_2 < 64$ のとき：<br>(a) `unpack_t (pack t p) = t` かつ `unpack_prim (pack t p) = p`<br>(b) $t_1 < t_2 \Rightarrow \text{pack}(t_1, p_1) <_{\text{u64}} \text{pack}(t_2, p_2)$ | `BitVec 64` + `bv_decide` |
| **`T-SEG-03`** | **ソーティングネットワークの正当性**: 任意の `events : Vector UInt64 n`（$n \in \{0,1,2,3,4\}$、および挿入ソート）に対し、`sort_events` の出力は昇順（`Pairwise (· ≤ ·)`）かつ入力の順列（`Perm`）である。 | `omega` / `grind` / 場合分け（数行〜十数行） |
| **`T-SEG-04`** | **イベント配列の境界安全性**: `P-SEG-03`（$n_{\text{prims}} \le 64$）と `em, xm` の上位ビットゼロ前提の下で、`trace_ray_fast_soa` が書き込むイベント数 `n_ev` は常に $n_{\text{ev}} \le 2 n_{\text{prims}} \le 128 = \text{MAX\_SWEEP\_EVENTS}$ を満たす。 | `popcount` 上界 + `omega` |
| **`T-SEG-05`** | **スイープライン XOR 遷移の参照仕様等価性（理想実数モデル）**: $T_\varepsilon = 0$, $s_{\min}=0, s_{\max}=1$ の理想モデルにおいて、`T-SEG-01` を満たす各プリミティブ区間 $I_p$ から構築したソート済みイベント列に対して同時刻イベントを一括 XOR すると：<br>(a) 任意の隣接イベント間 $(\tau_k, \tau_{k+1})$ でスイープの `mask` は中点 $t_{\text{mid}}$ における真の所属ビットマスク $\text{mask}_{\text{spec}}(t_{\text{mid}})$ と一致する。<br>(b) 出力される無次元区間幅の総和は厳密に $\sum_k \Delta t_k = 1$（有効レイ時）となる。 | リスト帰納法 + プリミティブごとのビット独立性 |
| **`T-SEG-06`** | **バンドル AABB カリングと完全包含の健全性（実数モデル）**: `P-SEG-01`, `P-SEG-02` の下で：<br>(a) `aabb_disjoint` が真なら、バンドル内のどの線分 $\mathbf{r}_i([0,1])$ もプリミティブ $S_p$ と交差しない。<br>(b) Sphere / RPP の完全包含条件が真なら、バンドル内の全線分 $\mathbf{r}_i([0,1])$ が $S_p$ の厳密内部に含まれる（すなわち $t_0 < 0$ かつ $1 < t_1$）。 | 凸集合の性質 + Cauchy-Schwarz / 座標不等式（Mathlib） |
| **`T-SEG-07`** | **円柱の軸反転不変性・軸整列特殊化・タイト AABB 包含（実数モデル）**: `P-SEG-01` の下で：<br>(a) 有限円柱の定義は $\mathbf{u} \mapsto -\mathbf{u}$ で不変。<br>(b) $\mathbf{u} \in \{\pm \mathbf{e}_x, \pm \mathbf{e}_y, \pm \mathbf{e}_z\}$ のとき `AxisKind::X/Y/Z` の特殊化式は一般軸式と代数的に一致する。<br>(c) 任意の $\mathbf{p} \in S_{\text{cyl}}$ は `CylinderData::push` が計算する AABB 内に含まれる。 | ベクトル内積・Cauchy-Schwarz 不等式（Mathlib） |

---

## 6. 検証スコープの境界・注意事項

1. **0 測度境界（接線・面上レイ）の扱い**:
   - RPP のスラブ法では、レイが面と平行かつちょうど面上にあるとき `0.0 * inf = NaN` が発生し得ます。`F32x4::min` / `max` は全アーキテクチャ（NEON / SSE2 / Scalar）で NaN-ignoring に統一されており、面上をかすめるレイは交差長 0（miss）として扱われます。
   - 球の判別式は `disc > 0.0`（厳密不等号）なので接線は交差長 0（miss）として扱われます。
   - 点減衰核法の線積分に 0 測度区間は寄与しないため、これは物理的に妥当です。
2. **理想モデル（$T_\varepsilon = 0$）と実装（$T_\varepsilon = 10^{-6}$）の差**:
   - 実装では `next_t - ev_t < T_EPSILON` の近接イベントを同一時刻に畳み込みます。もし $k$ 個のイベントが互いに $T_\varepsilon$ 未満ずつ連鎖的に並ぶと、先頭 `ev_t` 基準で $T_\varepsilon$ 以内が 1 グループにまとまります（これは基準 `ev_t` を固定しているため連鎖暴走は起きません）。
   - この浮動小数点境界の振る舞いは、`test_sweep_line_lut_and_compiled_match_reference`（5,000 本のランダムレイで中点参照実装と比較）によって検証します。
3. **同心球キャッシュ・同軸円柱キャッシュの等価性**:
   - `SphereData` の `cached_center` および `CylinderData` の `cached_axis` / `cached_center` は、連続する同心球・同軸円柱間で `b`, `oc2`, `inv_a`, `inv_vw` を再利用する純粋な共通部分式除去（CSE）であり、丸め誤差を除き同一の結果を返します（`test_coaxial_xyz_cylinders_and_concentric_spheres_and_culling` で検証済み）。
