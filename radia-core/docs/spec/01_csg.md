# 01. CSG 論理・検証・コンパイラ・評価器仕様

- **対象コード**: [csg/logic.rs](../../src/csg/logic.rs), [csg/mod.rs](../../src/csg/mod.rs)
- **依存**: 完全に純粋な離散論理（`f32`・3D 幾何・SIMD 非依存）
- **Lean 4 形式化難易度**: ★☆☆（最初の形式化対象として最適。Mathlib 不要、Lean 4 標準 + `BitVec 64` / `bv_decide` で完結可能）

---

## 1. データ型と定数

### 1.1 定数

| 記号 / Rust 定数 | 値 | 意味 |
|---|---|---|
| `MAX_PRIMITIVES` | `64` | プリミティブ総数の上限（プリミティブ ID は `0..64`） |
| `MAX_RPN_STACK_DEPTH` | `64` | `eval_rpn` の 64-bit スタックの最大中間深さ |
| `CSG_CACHE_LEN` | `256` | ダイレクトマップキャッシュのスロット数（$2^8$） |
| `NONE_MATERIAL_U16` | `65535` (`u16::MAX`) | 真空（`None`）を表す packed 値 |
| `EMPTY_CACHE_SENTINEL` | `65534` (`u16::MAX - 1`) | キャッシュ未使用スロットを表す番兵 |
| `CACHE_HASH_MULT` | `0x9E37_79B9_7F4A_7C15` | 64-bit マスクのハッシュ乗数 |

### 1.2 型定義（Lean 4 対応）

```text
MaterialIndex := Nat               -- Rust: usize
PrimMask      := BitVec 64         -- Rust: u64（ビット p が 1 ⇔ 点がプリミティブ p に属する）

inductive Instruction where
  | union                          -- 2引数論理和: a || b
  | intersection                   -- 2引数論理積: a && b
  | difference                     -- 2引数差集合: a && !b
  | complement                     -- 1引数補集合: !a
  | pushPrimitive (id : Nat)       -- プリミティブ id の所属ビットを積む

structure Cell where
  instructions : List Instruction
  materialId   : MaterialIndex

structure WorldLogic where
  nPrims : Nat
  cells  : List Cell
```

---

## 2. 前提条件（Preconditions）と不変条件（Invariants）

### 2.1 `World::validate()` が保証する前提条件

`World::validate()` が `Ok(())` を返すとき、以下がすべて成立します。

1. **`P-CSG-01`（プリミティブ数上限）**:
   $$0 \le n_{\text{prims}} \le 64$$
2. **`P-CSG-02`（参照プリミティブ ID 範囲）**:
   すべてのセルのすべての `PushPrimitive(id)` について
   $$id < n_{\text{prims}} \le 64$$
3. **`P-CSG-03`（RPN 命令列の整形式性とスタック深さ上限）**:
   すべてのセルの命令列 $I = [o_0, \dots, o_{m-1}]$ について、$m \ge 1$ であり、初期深さ $d_0 = 0$ から各命令の遷移
   - `PushPrimitive(_)`: $d_{k+1} = d_k + 1$、かつ $d_{k+1} \le 64$
   - `Union | Intersection | Difference`: $d_k \ge 2$ かつ $d_{k+1} = d_k - 1$
   - `Complement`: $d_k \ge 1$ かつ $d_{k+1} = d_k$

   が途中で失敗せず、最終深さ $d_m = 1$ を満たす。

### 2.2 評価時に呼び出し側が満たすべき前提条件

4. **`P-CSG-04`（上位ビットゼロ前提）**:
   `CsgEvaluator::eval_mask(mask, cache)` を呼ぶ際、`LutInline` / `Lut` バックエンドが選ばれている場合は、マスクの有効ビットが `n_prims` 未満に収まっていること：
   $$\forall p \ge n_{\text{prims}},\; \text{bit}(mask, p) = 0 \quad (\text{すなわち } mask < 2^{n_{\text{prims}}})$$
   （`Compiled` / `CompiledConjunction` は任意の `u64` でも境界外アクセスしないが、幾何的には同じ前提を満たす。）

5. **`P-CSG-05`（キャッシュ不変条件）**:
   `cache : Array (BitVec 64 × UInt16)`（長さ `256`）は、セル列 `cells` に対してすべてのスロット $s \in [0, 255]$ で次を満たす（これを $\mathrm{CacheInv}(\text{cells}, \text{cache})$ と呼ぶ）：
   - `cache[s].snd == EMPTY_CACHE_SENTINEL`（未使用）、または
   - `cache[s].snd == NONE_MATERIAL_U16` かつ $\mathrm{evalCellsSpec}(\text{cells}, \text{cache}[s].\text{fst}) = \text{None}$、または
   - `cache[s].snd < EMPTY_CACHE_SENTINEL` かつ $\mathrm{evalCellsSpec}(\text{cells}, \text{cache}[s].\text{fst}) = \text{Some}(\text{cache}[s].\text{snd})$。

   初期キャッシュ `[(0, EMPTY_CACHE_SENTINEL); 256]` は任意の `cells` に対して自明に $\mathrm{CacheInv}$ を満たします。

---

## 3. 参照仕様（Reference Semantics）

最適化やビットパックを一切含まない、最も単純な数学的定義です。Lean 4 ではまずこれを `def` で書きます。

### 3.1 リストスタックによる RPN 評価 `evalRpnSpec`

スタックを `List Bool`（先頭がトップ）として定義します。

```text
stepSpec (mask : BitVec 64) (stk : List Bool) : Instruction → Option (List Bool)
  | pushPrimitive id => some (mask.getLsbD id :: stk)
  | union            => match stk with | b :: a :: rest => some ((a || b) :: rest)  | _ => none
  | intersection     => match stk with | b :: a :: rest => some ((a && b) :: rest)  | _ => none
  | difference       => match stk with | b :: a :: rest => some ((a && !b) :: rest) | _ => none
  | complement       => match stk with | a :: rest      => some ((!a) :: rest)      | _ => none
```

全命令を左から畳み込んだ結果が `some [res]` のとき `res` を返します。

### 3.2 セル列評価 `evalCellsSpec`

セルは**先頭優先（first-match wins）**で評価され、どのセルにも属さなければ真空（`none`）となります。

```text
evalCellsSpec (cells : List Cell) (mask : BitVec 64) : Option MaterialIndex
  | []      => none
  | c :: cs => if evalRpnSpec c.instructions mask then some c.materialId else evalCellsSpec cs mask
```

---

## 4. 実装モデル（Optimized Implementation）

### 4.1 64-bit ビットパック RPN 評価 `eval_rpn`

- 状態は `(stack : BitVec 64, top : Nat)`。
- 論理スタックの底から $i$ 番目（$0 \le i < top$）を `stack` のビット $i$ に格納します。
- **ループ不変条件（`Inv-RPN-BitStack`）**:
  各ステップ後に以下が成立します。
  1. $top = \text{stk}_{\text{spec}}.\text{length} \le 64$
  2. $\forall i < top,\; \text{bit}(stack, i) = \text{stk}_{\text{spec}}[\text{底から } i \text{ 番目}]$
  3. $\forall i \ge top,\; \text{bit}(stack, i) = 0$（上位ゴミビットが存在しないこと。`PushPrimitive` で `|=` を使うため必須）

### 4.2 抽象解釈コンパイラ `compile_csg`

各 RPN 式を以下の抽象ドメイン `AbstractExpr` 上で評価し、`CompiledPredicate` へ変換します。

```text
inductive AbstractExpr where
  | conjunction (care expected : BitVec 64)
  | alwaysFalse
  | general
```

- **表現不変条件（`Inv-Conj`）**:
  `conjunction care expected` は常に次を満たす：
  $$(\text{expected} \mathbin{\&} \neg \text{care}) = 0$$
- **意味写像 $\gamma(\text{expr}, \text{mask})$**:
  - `alwaysFalse`: $\text{false}$
  - `conjunction care expected`: $(\text{mask} \mathbin{\&} \text{care}) == \text{expected}$
  - `general`: 任意（過近似＝元の RPN 式へフォールバック）

- **抽象演算規則**:
  - `PushPrimitive(id)`（$id < 64$）: `conjunction (1 <<< id) (1 <<< id)`
  - `Complement`: トップが `conjunction care expected` かつ $\mathrm{popcount}(care) = 1$ のときのみ `conjunction care (expected ^^^ care)`、それ以外は `general`
    - *注意*: $\mathrm{popcount}(care) \ge 2$ の否定はド・モルガンの法則で論理和（Disjunction）になり単一マスクでは表せないため `general` へ逃がす。
  - `Intersection`:
    - どちらかが `alwaysFalse` → `alwaysFalse`
    - 両方が `conjunction (ca, ea)` と `conjunction (cb, eb)` のとき、`common = ca & cb` とおき：
      - `(ea & common) != (eb & common)` → 同一プリミティブに真と偽を同時要求するため矛盾 → `alwaysFalse`
      - 一致 → `conjunction (ca | cb) (ea | eb)`
    - それ以外 → `general`
  - `Difference`（$A \setminus B = A \land \neg B$）:
    - `(alwaysFalse, _)` → `alwaysFalse`
    - `(a, alwaysFalse)` → `a`
    - `(conjunction (ca, ea), conjunction (cb, eb))` かつ $\mathrm{popcount}(cb) = 1$ のとき、`neg_eb = eb ^^^ cb` とし `Intersection` と同様に結合または矛盾判定
    - それ以外 → `general`
  - `Union`: 常に `general`

- `try_compile_cell` は `AlwaysFalse` のセルをドロップします（どんなマスクでも偽なので、`evalCellsSpec` の先頭一致結果に影響しない）。

### 4.3 多バックエンド評価器 `CsgEvaluator`

`CsgEvaluator::build_from_parts(cells, n_prims, num_sources)` は以下のいずれかを選択します。

1. `Empty`: セルが空、または全セルが `AlwaysFalse` に簡約された場合。常に `None`。
2. `LutInline { table: [u16; 64] }`: `n_prims <= 6` かつ全 `material_id < 65535` のとき。`0..(1 << n_prims)` を事前計算。
3. `Lut { table: Vec<u16> }`: `7 <= n_prims <= 12` かつ `num_sources >= (1 << n_prims)` かつ全 `material_id < 65535` のとき。全 $2^{n_{\text{prims}}}$ エントリを事前計算。
4. `CompiledConjunction { cells: Vec<(u64, u64, u16)> }`: 残存セルがすべて `Conjunction` かつ全 `material_id < EMPTY_CACHE_SENTINEL`（`< 65534`）のとき。ダイレクトマップキャッシュ付き。
5. `Compiled { cells: Vec<CompiledCell> }`: 一般ケース。ダイレクトマップキャッシュ付き（ただし `material_id >= EMPTY_CACHE_SENTINEL` の結果はキャッシュに書き込まずそのまま返す）。

キャッシュのスロット計算：
$$\text{slot}(mask) = \left((mask \cdot_{\text{u64}} \text{0x9E37\_79B9\_7F4A\_7C15}) \gg 56\right) \in [0, 255]$$

---

## 5. Lean 4 で証明すべき定理一覧

| 定理 ID | 命題（形式化対象） | 証明の道具（目安） |
|---|---|---|
| **`T-CSG-01`** | **バリデーションによる実行安全性**: `P-CSG-02`, `P-CSG-03` を満たす命令列 $I$ と任意の $mask$ に対し、`evalRpnSpec I mask` は失敗せず一意の `Bool` を返す。 | リスト長に関する帰納法 |
| **`T-CSG-02`** | **ビットパック RPN 評価の等価性**: `P-CSG-02`, `P-CSG-03` を満たす $I$ と任意の `mask : BitVec 64` に対し、`eval_rpn I mask = evalRpnSpec I mask`（ループ不変条件 `Inv-RPN-BitStack` の保存）。 | 帰納法 + `bv_decide` |
| **`T-CSG-03`** | **`Conjunction` 表現不変条件の保存**: `compile_csg` の実行中、スタック上のすべての `AbstractExpr.conjunction care expected` は `(expected &&& ~~~care) = 0` を満たす。 | 帰納法 + `bv_decide` |
| **`T-CSG-04`** | **抽象解釈コンパイラの健全性**: `P-CSG-02`, `P-CSG-03` を満たす $I$ について、`p = compile_csg I` とするとき任意の `mask : BitVec 64` で：<br>・`p = AlwaysFalse` $\Rightarrow$ `evalRpnSpec I mask = false`<br>・`p = Conjunction care exp` $\Rightarrow$ `((mask &&& care) == exp) = evalRpnSpec I mask`<br>・`p = Rpn I'` $\Rightarrow$ `I' = I` | 抽象スタックと具体スタックの対応関係に関する帰納法 + `bv_decide` |
| **`T-CSG-05`** | **`AlwaysFalse` セル除去の等価性**: `cells` から常に `false` を返すセルを取り除いても、任意の `mask` で `evalCellsSpec` の結果は不変。 | リスト帰納法（数行） |
| **`T-CSG-06`** | **キャッシュ不変条件の保存とヒットの正当性**: $\mathrm{CacheInv}(\text{cells}, \text{cache})$ の下で、`Compiled` / `CompiledConjunction` の `eval_mask` を実行すると：<br>(a) 返り値は `evalCellsSpec cells mask` に等しい。<br>(b) 更新後の `cache'` も $\mathrm{CacheInv}(\text{cells}, \text{cache}')$ を満たす。<br>(c) `cache_slot_index mask < 256`（配列境界安全）。 | 場合分け + `T-CSG-04`, `T-CSG-05` + `omega` |
| **`T-CSG-07`** | **全バックエンドの等価性**: `World::validate()` が通る任意の `World`、`num_sources`、前提 `P-CSG-04` を満たす任意の `mask`、および $\mathrm{CacheInv}$ を満たす `cache` に対し、`CsgEvaluator::build` が選ぶどのバックエンドでも `eval_mask` の返り値は `evalCellsSpec cells mask` と一致する。 | `T-CSG-04`, `T-CSG-05`, `T-CSG-06` の統合 |

---

## 6. 今回のコード見直しで明文化・修正した点

仕様化にあたり、実装上の暗黙前提を以下の通り整理しました。

1. **RPN ビットスタック深さ上限の明示化**: `validate_csg_instructions` に `MAX_RPN_STACK_DEPTH = 64` のチェック（`StackOverflow`）を追加し、`eval_rpn` のシフトオーバーフローを事前検証で排除しました。
2. **プリミティブ数上限の `World::validate()` での強制**: セルから未参照のプリミティブが 65 個以上あっても `primitive.rs` 側で `1u64 << global_idx` が溢れないよう、`World::validate()` で `primitives.len() <= MAX_PRIMITIVES`（`TooManyPrimitives`）を直接検証するようにしました。
3. **純粋離散モジュール `csg/logic.rs` の分離**: `FlatCSG::evaluate_bitmask` と `eval_rpn` の重複を解消し、`compile_csg` を `material_id` 非依存の純粋関数に分離して、スイープライン（`csg/sweep.rs`）およびジオメトリコンテナ（`csg/mod.rs`）と責務を分けました。
4. **番兵定数と前提条件の明示**: `NONE_MATERIAL_U16` / `EMPTY_CACHE_SENTINEL` の役割を明示し、`Lut` / `LutInline` に `mask < table.len()` の `debug_assert!` を追加しました。
