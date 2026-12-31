# 05. 体積線源の離散化と強度正規化仕様

- **対象コード**: [source.rs](../../src/source.rs)
- **Lean 4 形式化難易度**: ★☆☆〜★★☆（点数・総強度保存は ★☆☆、3D 座標包含と正規直交基底は実数ベクトル代数 ★★☆）

---

## 1. データ型

```text
structure PointSource where
  position  : Vec3R
  intensity : ℝ          -- この代表点に割り当てられた線源強度
```

Rust 側では SIMD デインターリーブ読み込み（`RayBatch64::fill_from_sources` の `load_deinterleave_4`）のため、`#[repr(C, align(16))]` かつ `size_of == 16`, `offset_of!(position) == 0`, `offset_of!(intensity) == 12` のメモリレイアウトをコンパイル時 `const assert!` で固定しています。

---

## 2. 前提条件（Preconditions）

各生成関数は以下を前提とします（`radia-input` 側のバリデーションで検証されます）：

1. **`P-SRC-01`（共通）**:
   - すべての分割数 $n_* \ge 1$。
   - 総強度 $I_{\text{total}} \ge 0$（通常 $> 0$）。
2. **`P-SRC-02`（円柱線源 `generate_cylinder_source`）**:
   - $H = \|\mathbf{a}\| > 0$（`axis` は非ゼロベクトル）、半径 $R > 0$。
3. **`P-SRC-03`（直方体線源 `generate_cuboid_source`）**:
   - $x_{\min} < x_{\max},\; y_{\min} < y_{\max},\; z_{\min} < z_{\max}$。
4. **`P-SRC-04`（球線源 `generate_sphere_source`）**:
   - 半径 $R > 0$。

---

## 3. 参照仕様（Reference Semantics）

各体積線源は、対応する直交座標／円筒座標／球座標の空間を各軸一様に分割し、セル中心（中点則）に点線源を配置して体積要素に比例する重みで総強度 $I_{\text{total}}$ を配分します。

### 3.1 円柱線源（`generate_cylinder_source`）

- 軸方向単位ベクトル $\mathbf{w} = \mathbf{a} / \|\mathbf{a}\|$ に対し、右手正規直交基底 $(\mathbf{u}, \mathbf{v}, \mathbf{w})$ を構成：
  $$\mathbf{u}_0 = (w_y - w_z,\; w_z - w_x,\; w_x - w_y)$$
  $\|\mathbf{u}_0\| < \text{EPSILON}$（すなわち $\mathbf{w} \approx \pm(1,1,1)/\sqrt{3}$）のときは $\mathbf{u}_0 = (1, -1, 0)$ に切替え、$\mathbf{u} = \mathbf{u}_0 / \|\mathbf{u}_0\|$, $\mathbf{v} = \mathbf{w} \times \mathbf{u}$ とする。
- 分割幅: $\Delta r = R / n_r,\; \Delta\theta = 2\pi / n_c,\; \Delta z = H / n_h$。
- 各格子点 $(i, j, k) \in [0, n_r) \times [0, n_c) \times [0, n_h)$：
  $$r_i = (i + 0.5)\Delta r,\quad \theta_j = (j + 0.5)\Delta\theta,\quad z_k = (k + 0.5)\Delta z$$
  $$\mathbf{p}_{i,j,k} = \mathbf{s} + r_i \cos\theta_j \,\mathbf{u} + r_i \sin\theta_j \,\mathbf{v} + z_k \mathbf{w}$$
- 体積要素重み: $W_{i,j,k} = r_i$（体積要素 $r\,\mathrm{d}r\,\mathrm{d}\theta\,\mathrm{d}z$ に比例）、正規化強度 $I_{i,j,k} = I_{\text{total}} \cdot W_{i,j,k} / \sum W$。

### 3.2 直方体線源（`generate_cuboid_source`）

- 分割幅: $\Delta x = (x_{\max} - x_{\min})/n_x$ 等。
- 各格子点 $(i, j, k)$: $x_i = x_{\min} + (i + 0.5)\Delta x$ 等、一様強度 $I_{i,j,k} = I_{\text{total}} / (n_x n_y n_z)$。

### 3.3 球線源（`generate_sphere_source`）

- 分割幅: $\Delta r = R / n_r,\; \Delta\theta = \pi / n_\theta,\; \Delta\phi = 2\pi / n_\phi$。
- 各格子点 $(i, j, k)$: $r_i = (i + 0.5)\Delta r,\; \theta_j = (j + 0.5)\Delta\theta \in (0, \pi),\; \phi_k = (k + 0.5)\Delta\phi$。
  $$\mathbf{p}_{i,j,k} = \mathbf{c} + (r_i \sin\theta_j \cos\phi_k,\; r_i \sin\theta_j \sin\phi_k,\; r_i \cos\theta_j)$$
- 体積要素重み: $W_{i,j,k} = r_i^2 \sin\theta_j$（体積要素 $r^2 \sin\theta\,\mathrm{d}r\,\mathrm{d}\theta\,\mathrm{d}\phi$ に比例）、正規化強度 $I_{i,j,k} = I_{\text{total}} \cdot W_{i,j,k} / \sum W$。

---

## 4. Lean 4 で証明すべき定理一覧

| 定理 ID | 命題（形式化対象） | 証明の道具（目安） |
|---|---|---|
| **`T-SRC-01`** | **円柱基底の正規直交性（理想実数モデル）**: 任意の単位ベクトル $\mathbf{w}$ に対し、$\mathbf{u}_0 = (w_y - w_z, w_z - w_x, w_x - w_y)$ は $\mathbf{u}_0 \cdot \mathbf{w} = 0$ を満たし、$\mathbf{u}_0 = \mathbf{0} \iff w_x = w_y = w_z = \pm 1/\sqrt{3}$ である。そのときフォールバック $(1, -1, 0)$ も $\mathbf{w}$ と直交し、$(\mathbf{u}, \mathbf{v}, \mathbf{w})$ は右手正規直交基底をなす。 | ベクトル内積・外積の代数展開（`ring` / `nlinarith`） |
| **`T-SRC-02`** | **生成点数**: 各生成関数が返す `PointSource` の個数はそれぞれ $n_c n_h n_r$、$n_x n_y n_z$、$n_r n_\theta n_\phi$ に等しい。 | リスト長・直積サイズ（`omega`） |
| **`T-SRC-03`** | **重みの正値性（ゼロ除算不在）**: `P-SRC-01` 〜 `P-SRC-04` の下で、すべての格子点の重み $W_{i,j,k} > 0$（特に球線源では $0 < \theta_j < \pi \Rightarrow \sin\theta_j > 0$）、したがって総重み $\sum W > 0$。 | 実数不等式 + $\sin$ の正値性（Mathlib） |
| **`T-SRC-04`** | **総強度保存（実数モデル）**: すべての生成関数において $\sum_k I_k = I_{\text{total}}$、かつ各点の強度 $I_k \ge 0$。 | 総和の定数倍（`Finset.mul_sum`） |
| **`T-SRC-05`** | **幾何的包含性**: 生成されるすべての代表点 $\mathbf{p}$ は、それぞれの定義体積（円柱・直方体・球）の**厳密な内部**に含まれる。 | 三角関数恒等式 $\cos^2 + \sin^2 = 1$ + 中点不等式 |

---

## 5. 検証スコープの境界・注意事項

- 実装では `total_weight` の積算と `scale` 計算を `f64` で行ったあと `f32` にキャストしているため、総強度和は `f32` 丸め誤差（相対 $\sim 10^{-6}$）を含みます。
- 円柱のフォールバック分岐（`u_norm < EPSILON`）では、`w` が厳密な $\pm(1,1,1)/\sqrt{3}$ から $10^{-6}$ 未満だけズレた場合に `(1, -1, 0)` と `w` の直交誤差が $O(10^{-6})$ 残ります（実用上問題ありませんが、完全直交が欲しければ Gram-Schmidt 射影 `u - (u·w)w` を 1 回通すことで除去できます）。
