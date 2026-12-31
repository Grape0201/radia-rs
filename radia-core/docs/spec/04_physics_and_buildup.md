# 04. 減衰係数・ビルドアップモデル・補間・LUT / SIMD 近似仕様

- **対象コード**: [mass_attenuation.rs](../../src/mass_attenuation.rs), [buildup.rs](../../src/buildup.rs), [physics.rs](../../src/physics.rs), [simd_math.rs](../../src/simd_math.rs)
- **Lean 4 形式化難易度**:
  - モデル定義・境界条件・補間範囲・LUT インデックス安全性（`T-PHY-01` 〜 `T-PHY-04`）: **★★☆（実数解析・Mathlib 推奨）**
  - `f32` チェビシェフ LUT 近似誤差・SIMD 超越関数 ULP 誤差: **Rust 数値テスト／全数探索（$2^{32}$）で検証（Lean 非推奨）**

---

## 1. データ型と定数

### 1.1 定数

| 定数 | 値 | 役割 |
|---|---|---|
| `GP_TANH_NEG2_F64` | `-0.9640275800758169` ($\tanh(-2)$) | ANSI/ANS-6.4.3 Harima G-P 式の定数 |
| `GP_INV_DENOM_F64` | `1.0 / (1.0 - tanh(-2))` | Harima G-P 式の正規化係数 |
| `O_EPSILON` | `1e-6` | 光学的厚さ $\tau \approx 0$ の閾値 |
| `T_EPSILON` | `1e-6` | G-P 式の $|K - 1| < T_\varepsilon$ および $|x_k| < T_\varepsilon$ ガード |
| `E_EPSILON` | `1e-9` | エネルギー境界の一致判定閾値 |
| `LUT_BINS` | `256` | `BuildupCubicLut` の区間数（$u = \sqrt{\tau} \in [0, 8]$ を均等分割） |
| `LUT_MAX_U` | `8.0` | LUT の上限 $u_{\max} = 8$（$\tau \in [0, 64]$ mfp をカバー） |
| `LUT_DU` | `1.0 / 32.0` (`LUT_MAX_U / LUT_BINS`) | 1 ビンあたりの $u$ 幅 |
| `LUT_SCALE` | `32.0` (`1 / LUT_DU`) | $u \mapsto \text{bin index}$ のスケール係数 |
| `LUT_MAX_REL_ERR` | `2.5e-6` | LUT ビン受理基準 $|\Delta \ln B| \le 2.5 \times 10^{-6}$ |

### 1.2 型定義（Lean 4 対応）

```text
abbrev AtomicNumber  := Nat
abbrev MaterialIndex := Nat
abbrev GroupIndex    := Nat

structure MaterialDef where
  density     : ℝ                         -- ρ ≥ 0 [g/cm³]
  composition : List (AtomicNumber × ℝ)   -- (Z, weight_fraction w_Z)

inductive BuildupModel where
  | constant (v : ℝ)
  | taylor   (a alpha1 alpha2 : ℝ)
  | berger   (c d : ℝ)
  | gp       (a b c d xk : ℝ)
  | table    (xs ys : List ℝ)
```

---

## 2. 前提条件（Preconditions）と表現不変条件（Invariants）

1. **`P-PHY-01`（材料定義の妥当性）**:
   - $\rho \ge 0$、すべての重量分率 $w_Z \ge 0$（通常 $\sum_Z w_Z = 1$）。
   - `MassAttenuationProvider::get_mass_attenuation(z, E)` は非負有限値を返す。
2. **`P-PHY-02`（`BuildupModel::Table` の整形式性）**:
   - `optical_thicknesses.len() == buildup_factors.len()`。
   - `optical_thicknesses` は有限値かつ狭義単調増加（$x_0 < x_1 < \dots < x_{n-1}$）。
   - 評価引数 `optical_thickness` は非 NaN。
3. **`P-PHY-03`（`GPBuildupProvider` のエネルギーグリッド）**:
   - 登録データは `insert_data` によりエネルギー昇順ソートされ、すべての $E_i > 0$（対数 $\ln E_i$ が定義可能）。
   - 外挿（$E < E_{\min}$ または $E > E_{\max}$）はエラー（`EnergyTooLow` / `EnergyTooHigh`）で拒否する。
4. **`Inv-LUT`（`BuildupCubicLut` の範囲不変条件）**:
   - LUT が生成されたとき、連続有効ビン区間 $[\text{start}, \text{end})$ は $\text{start} \in \{0, 1\}$、$\text{end} \le 256$、$\text{end} - \text{start} \ge 8$ を満たす。
   - $\text{min\_valid\_ot} = (\text{start} \cdot \Delta u)^2$、$\text{max\_valid\_ot} = (\text{end} \cdot \Delta u - 10^{-5})^2$。
   - したがって任意の $\tau \in [\text{min\_valid\_ot}, \text{max\_valid\_ot})$ に対して
     $$\text{start} \le \lfloor \sqrt{\tau} \cdot \text{LUT\_SCALE} \rfloor < \text{end} \le 256$$

---

## 3. 参照仕様（Reference Semantics）

### 3.1 線減衰係数（巨視的断面積）

材料 $m$・エネルギー群 $g$（エネルギー $E_g$）に対する線減衰係数 $\mu_{m,g}\;[\mathrm{cm^{-1}}]$：
$$\mu_{m,g} = \rho_m \sum_{Z} w_{m,Z} \left(\frac{\mu}{\rho}\right)_{Z}(E_g)$$

### 3.2 ビルドアップ係数 $B(x)$（$x = \tau \ge 0$）

1. **Constant**: $B(x) = v$
2. **Taylor**: $B(x) = A e^{-\alpha_1 x} + (1 - A) e^{-\alpha_2 x}$
3. **Berger**: $B(x) = 1 + C x e^{D x}$
4. **Geometric Progression（ANSI/ANS-6.4.3-1991 Harima 式）**:
   - $x \le O_\varepsilon$: $B(x) = 1$
   - $x > O_\varepsilon$:
     $$T(x) = \begin{cases} 0 & (|x_k| < T_\varepsilon) \\ \dfrac{\tanh(x / x_k - 2) - \tanh(-2)}{1 - \tanh(-2)} & (\text{otherwise}) \end{cases}$$
     $$K(x) = c\, x^a + d\, T(x)$$
     $$B(x) = \begin{cases} 1 + (b - 1) x & (|K(x) - 1| < T_\varepsilon) \\ 1 + (b - 1) \dfrac{K(x)^x - 1}{K(x) - 1} & (\text{otherwise}) \end{cases}$$
5. **Table（区分線形補間 + 端点クランプ）**:
   - 空テーブルなら $1$。
   - $x \le x_0 \Rightarrow y_0$、$x \ge x_{n-1} \Rightarrow y_{n-1}$。
   - $x_i \le x \le x_{i+1}$ なら $y_i + \dfrac{x - x_i}{x_{i+1} - x_i}(y_{i+1} - y_i)$。

### 3.3 G-P パラメータの対数線形補間（`GPBuildupProvider::interpolate`）

区間 $E_1 \le E \le E_2$（$E_1 < E_2$）に対し重み
$$w = \frac{\ln E - \ln E_1}{\ln E_2 - \ln E_1} \in [0, 1]$$
で各パラメータ $p \in \{a, b, c, d, x_k\}$ を $p(E) = p_1 + w(p_2 - p_1)$ と線形補間します。

---

## 4. 実装モデル（Optimized Implementation）

### 4.1 事前展開 `PreparedBuildup` と `all_buildup_constant_one`

`MaterialPhysicsTable` 生成時に、全エントリを定数展開済みの `PreparedBuildup`（`one_minus_a`, `neg_alpha1`, `b_minus_1`, `inv_xk`, `d_scaled` 等）へ変換し、全エントリが `Constant(1.0)` かどうかを `all_buildup_constant_one` にキャッシュします。

### 4.2 検証済み区分 3 次チェビシェフ LUT（`BuildupCubicLut`）

- 変数変換 $u = \sqrt{\tau} \in [0, 8]$ 上の 256 ビンそれぞれで、4 点チェビシェフ節点から $\ln B(u^2)$ の 3 次多項式 $c_0 + c_1 t + c_2 t^2 + c_3 t^3$（$t \in [0, 1]$）を `f64` で構築して `f32` 係数を格納します。
- 各ビンで 7 個のサンプル点 `t ∈ {0.0, 0.08, 0.25, 0.5, 0.75, 0.92, 1.0}` について `|pred_ln - exact_ln| <= 2.5e-6` を満たすことを生成時に自己検証し、連続有効範囲 `[min_valid_ot, max_valid_ot)` のみを受理します。
- ホットパス（`eval_attenuated_buildup_x4/x8`）では、全レーンが有効範囲（または $\tau \le O_\varepsilon$）に収まるとき、減衰とビルドアップを単一の `exp(ln(B(ot)) - ot)` に融合評価します。範囲外・LUT なしの場合は `eval_att_and_buildup_x4_exact` → さらに極端値（$\tau > 80$, $\tau < 0$, $K(x) \le 0$）はスカラ `get_buildup` へフォールバックします。

### 4.3 高速 SIMD 超越関数（`simd_math.rs`）

| 関数 | アルゴリズム | 適用範囲・クランプ | 目標精度 |
|---|---|---|---|
| `exp_f32x4` / `exp_f32x8` | Cody-Waite 範囲縮小 + 6 次 Estrin 多項式 | $x < -87.33 \Rightarrow 0$、$x \ge 88.72 \Rightarrow +\infty$ | 相対 $\le 10^{-5}$（実測 1〜2 ULP） |
| `exp_neg_f32x4` / `x8` / AVX2 | `exp(-ot)` 専用（上側オーバーフロー判定省略） | $ot \ge 0$、$ot > 87.33 \Rightarrow 0$ | 相対 $\le 10^{-5}$ |
| `exp2_f32x4` | 6 次 Estrin 多項式 | $x < -126 \Rightarrow 0$、$x \ge 128 \Rightarrow +\infty$ | 相対 $\le 10^{-5}$ |
| `log2_f32x4` | `frexp_pos` + 7 次チェビシェフ（除算なし） | 正の有限正規化 `f32` | 相対 $\le 10^{-5}$（実測 $< 10^{-7}$） |
| `pow_f32x4(x, y)` | `exp2(y * log2(x))` | $x > 0$ 有限正規化 `f32` | 相対 $\le 10^{-5}$ |
| `tanh_f32x4` | $|x| < 0.1$: 5 次マクローリン、$|x| \ge 0.1$: $(1-e^{-2|x|})/(1+e^{-2|x|})$ | 全有限 `f32` | 相対・絶対 $\le 10^{-5}$ |

---

## 5. Lean 4 で証明すべき定理一覧

| 定理 ID | 命題（形式化対象） | 証明の道具（目安） |
|---|---|---|
| **`T-PHY-01`** | **G-P 式の極限連続性・境界値（実数解析）**:<br>(a) 任意の $a, b, c, d, x_k$ に対し $B(1) = b$（$K(1) \neq 1$ でも $K(1) = 1$ でも成立）。<br>(b) 任意の $x > 0$ に対し $\lim_{K \to 1} \left(1 + (b - 1)\dfrac{K^x - 1}{K - 1}\right) = 1 + (b - 1)x$（$|K - 1| < T_\varepsilon$ 分岐の連続接続）。 | ロピタルの定理 / 微分定義（Mathlib） |
| **`T-PHY-02`** | **Taylor / Berger の $x = 0$ 境界値**: 任意の $A, \alpha_1, \alpha_2, C, D$ に対し $B_{\text{Taylor}}(0) = 1$、$B_{\text{Berger}}(0) = 1$。 | 代数簡約（`ring` / `simp`） |
| **`T-PHY-03`** | **`Table` 二分探索補間と対数線形補間の凸包性**:<br>(a) `P-PHY-02` の下で `Table` 補間の重み $w = (x - x_i)/(x_{i+1}-x_i) \in [0, 1]$ かつ $B(x)$ は $\min(y_i, y_{i+1})$ と $\max(y_i, y_{i+1})$ の間にある。<br>(b) `P-PHY-03` の下で対数線形補間の重み $w \in [0, 1]$ かつ補間パラメータは端点の凸結合である。 | `log` の狭義単調性 + 線形不等式（Mathlib） |
| **`T-PHY-04`** | **LUT インデックス安全性と融合恒等式**:<br>(a) `Inv-LUT` を満たす LUT に対し、$\tau \in [\text{min\_valid\_ot}, \text{max\_valid\_ot})$ なら $\text{start} \le \lfloor \sqrt{\tau} \cdot 32 \rfloor < \text{end} \le 256$。<br>(b) 任意の $B > 0$ に対し $e^{\ln B - \tau} = e^{-\tau} \cdot B$。 | 実数 `exp` / `log` 恒等式 + 不等式 |
| **`T-PHY-05`** | **線減衰係数の非負性**: `P-PHY-01` の下で $\mu_{m,g} \ge 0$。 | 非負和の非負性（数行） |

---

## 6. 検証スコープの境界・注意事項

- **`BuildupCubicLut` と `simd_math.rs` の数値精度は Lean 4 ではなく Rust テストで保証します**:
  - `test_buildup_cubic_lut_dense_accuracy_and_fallback`: 0〜90 mfp の密サンプリングで LUT とフォールバックの相対誤差 $\le 10^{-5}$ を確認。
  - `test_exp_accuracy`, `test_exp2_accuracy`, `test_ln_log2_accuracy`, `test_pow_accuracy`, `test_tanh_accuracy`, `test_exp_neg_and_f32x8`: 各 SIMD 近似の精度を確認。
  - さらに完全な単精度保証が必要な場合は、1 変数関数（`exp_f32x4`, `exp2_f32x4`, `log2_f32x4`, `tanh_f32x4`）について Rust で全 $2^{32}$ パターンを並列全数検査するテストを追加可能です。
- **物理的妥当性**: G-P 式の NUREG/CR-5740 Table 3 との一致は `test_gp_matches_nureg_cr_5740_table3_1mev` および `validation/` の Tier 2（117 点）で検証済みです。
