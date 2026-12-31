# radia-core 形式仕様ドキュメント — 全体概要

本ディレクトリは、`radia-core` の数理仕様・アルゴリズム契約・不変条件を整理し、**将来的に Lean 4 による形式検証（Verification）へ無理なく移行できる形**で文書化することを目的とします。

---

## 1. ドキュメント構成

| ファイル | 対象コード | 主な内容 | Lean 4 優先度 |
|---|---|---|---|
| `00_overview.md`（本書） | `lib.rs`, `constants.rs` | 全体パイプライン、単位系、定数、検証スコープの切り分け | 共通前提 |
| `01_csg.md` | `csg/logic.rs`, `csg/mod.rs` | RPN 検証・参照評価・抽象解釈コンパイラ・多バックエンド評価器とキャッシュ | **最優先（純粋離散・Mathlib不要）** |
| `02_ray_segmentation.md`（予定） | `primitive.rs`, `csg/sweep.rs` | プリミティブ交差区間、AABB カリング、`init`/`enter`/`exit` 分類、ソーティングネットワーク、スイープライン分割 | 高 |
| `03_kernel_and_stats.md`（予定） | `kernel.rs`, `stats.rs` | 点減衰核法カーネル、多層ビルドアップ材質選択、`mat_gen` 世代管理、統計量モノイド則 | 高 |
| `04_physics_and_buildup.md`（予定） | `mass_attenuation.rs`, `buildup.rs`, `physics.rs`, `simd_math.rs` | 線減衰係数、ビルドアップモデル、対数線形補間、LUT/SIMD 近似の精度契約 | 中〜低（数値テスト中心） |
| `05_source.md`（予定） | `source.rs` | 体積線源（円柱・直方体・球）の離散化と総強度保存 | 中 |

---

## 2. 計算パイプライン全体像

`radia-core` は点減衰核法（Point Kernel Method）により、点線源集合 $\{s_k\}$ から検出点 $\mathbf{d} \in \mathbb{R}^3$ への線量率を計算します。

```
PointSource[] + detector d
  │
  ├─(1) Ray 生成: レイ r(t) = o + t v,  v = d - o,  t ∈ [0, 1]   [primitive.rs]
  │       無効レイ判定: ‖v‖² < EPSILON2 のとき寄与 0
  │
  ├─(2) プリミティブ交差区間: 各凸プリミティブ p との交差区間 [t0, t1]  [primitive.rs]
  │       → ビットマスク (init, enter, exit) と (t_mins, t_maxs) へ圧縮
  │
  ├─(3) レイ分割 + CSG 評価:                                         [csg/sweep.rs, csg/logic.rs]
  │       [0, 1] 上のイベントを走査し、各区間の (Option<MaterialIndex>, Δs) を生成
  │
  ├─(4) 光学的厚さ & ビルドアップ材質選択:                            [kernel.rs]
  │       τ_g = Σ_m μ_{m,g} · L_m
  │       末尾 2 つの異なる材質ブロックの光学的厚さ比較によりビルドアップ材質を選択
  │
  └─(5) 線量率 & 統計量集約:                                          [kernel.rs, physics.rs, stats.rs]
          D = Σ_k (I_k / (4π ‖v_k‖²)) · Σ_g (C_g · f_g · exp(-τ_{k,g}) · B_{m*,g}(τ_{k,g}))
```

---

## 3. 単位系・座標系・基本型

### 3.1 物理量と単位

| 量 | 記号 | 型 | 単位 | 備考 |
|---|---|---|---|---|
| 座標・位置 | $\mathbf{o}, \mathbf{d}$ | `Vec3A` / `Vec3` (`f32`) | $\mathrm{cm}$ | 3次元右手直交座標系 |
| 距離・経路長 | $r, L_m, \Delta s$ | `f32`（積算は `f64`） | $\mathrm{cm}$ | 非負 |
| レイパラメータ | $t$ | `f32` | 無次元 | $t=0$ が線源、$t=1$ が検出点 |
| 光子エネルギー | $E$ | `f32` | $\mathrm{MeV}$ | 正値 |
| 密度 | $\rho$ | `f32` | $\mathrm{g/cm^3}$ | 非負 |
| 質量減衰係数 | $\mu/\rho$ | `f32` | $\mathrm{cm^2/g}$ | 非負 |
| 線減衰係数（巨視的断面積） | $\mu_{m,g}$ | `f32` | $\mathrm{cm^{-1}}$ | $\mu = \rho \sum_Z w_Z (\mu/\rho)_Z$ |
| 光学的厚さ | $\tau$ (`ot`) | `f32` | $\mathrm{mfp}$（無次元） | $\tau = \sum_m \mu_{m,g} L_m \ge 0$ |
| ビルドアップ係数 | $B(\tau)$ | `f32` | 無次元 | 通常 $B(0)=1$ |
| 線源強度 | $I_k$ | `f32` | $\mathrm{photons/s}$ 等 | 群比率 $f_g$ と換算係数 $C_g$ により最終単位が決まる |

### 3.2 精度・境界定数（`src/constants.rs`, `src/csg/`）

| 定数名 | 値 | 単位 | 役割 |
|---|---|---|---|
| `EPSILON` | `1e-6` | $\mathrm{cm}$ | 幾何距離・ゼロ長レイ・スラブ判定の許容幅 |
| `EPSILON2` | `1e-12` | $\mathrm{cm^2}$ | 距離二乗 `‖v‖²` のゼロ判定閾値（`EPSILON²`） |
| `T_EPSILON` | `1e-6` | 無次元 | レイパラメータ $t$ のイベント統合・微小セグメント除去、および $K \approx 1$, $x_k \approx 0$ の閾値 |
| `O_EPSILON` | `1e-6` | $\mathrm{mfp}$ | 光学的厚さ $\tau \approx 0$ の判定閾値（$\tau \le O_\varepsilon \Rightarrow B = 1$） |
| `E_EPSILON` | `1e-9` | $\mathrm{MeV}$ | エネルギー境界の一致判定閾値 |
| `SEGMENT_MIN` | `EPSILON` (`1e-6`) | 無次元 | レイ内イベントの有効下限（$t \le \text{SEGMENT\_MIN}$ は始点被覆として `init` 扱い） |
| `SEGMENT_MAX` | `1.0 - EPSILON` | 無次元 | レイ内イベントの有効上限（$t \ge \text{SEGMENT\_MAX}$ は終点以降として打ち切り） |
| `MAX_PRIMITIVES` | `64` | 個 | 64-bit ビットマスクで扱える最大プリミティブ数 |
| `MAX_RPN_STACK_DEPTH` | `64` | 段 | 64-bit ビットパック RPN スタックの最大中間深さ |
| `MAX_SWEEP_EVENTS` | `128` | 個 | 1 レイあたりの最大イベント数（`2 * MAX_PRIMITIVES`） |
| `BATCH_SIZE` | `64` | 本 | SIMD バッチあたりの最大レイ数 |

---

## 4. V&V（Verification & Validation）の役割分担

本リポジトリでは検証を 3 層に分離します。

1. **Lean 4 による形式検証（アルゴリズム・離散論理の Verification）**
   - 「高速化・圧縮・キャッシュ・ビット演算・状態機械」が、素朴な参照仕様と**任意の入力に対して等価であること**を数学的に証明します。
   - 対象例：CSG バリデーションと RPN 評価の安全性、抽象解釈コンパイラの健全性、LUT/キャッシュ評価器の等価性、ソーティングネットワーク、スイープラインの抽象モデル、`mat_gen` 世代管理、統計量 `merge_from` のモノイド則。
2. **Rust テスト / モデル検査（実装・数値精度・メモリ安全性の Verification）**
   - 浮動小数点 `f32` の丸め誤差、SIMD 近似関数（`exp_f32x4`, `log2_f32x4`, `tanh_f32x4`）、`BuildupCubicLut` の相対誤差上界（$2.5 \times 10^{-6}$）、`unsafe` SIMD の安全性は、単体テスト・リファレンス比較テスト・全数テスト（1変数 `f32`）・Miri/Kani で検証します。
3. **公開ベンチマーク比較（物理モデルの Validation）**
   - `validation/` の 5-Tier スイート（CNSC, ANSI/ANS-6.4.3, ANSI/ANS-6.6.1, OpenMC）により、物理的な妥当性を確認します。

---

## 5. 各仕様書の記述テンプレート（Lean 4 対応）

各仕様書は、Lean 4 の要素と 1 対 1 に対応するように次の見出しで統一します。

1. **データ型と定数** → Lean の `inductive` / `structure` / `abbrev`
2. **前提条件（Preconditions）と表現不変条件（Invariants）** → 定理の仮定・型の不変条件
3. **参照仕様（Reference Semantics）** → 最適化なしの素直な `def`
4. **実装モデル（Optimized Implementation）** → 高速化アルゴリズムの `def`
5. **定理一覧（Theorems）** → `theorem T-XXX-NN`（ID を振って Lean コードと紐付け可能にする）
6. **検証スコープの境界・注意事項** → Lean モデルが抽象化する箇所（例：浮動小数点、`unsafe` 等）
