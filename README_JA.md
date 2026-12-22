# Looped Transformersにおける記憶と計算の適応配分 ― CPU最小再現パッケージ

本パッケージは次の技術報告書に対応しています。

> **Looped Transformersにおける記憶と計算の適応配分に関する実証的研究 ― KV圧縮，ループ回数，および異深度履歴の混在**

主要な効果量と図表を、元リポジトリ・WSL・Drive・GPU・ネットワークに依存せず CPU のみで再現・検証するための独立した最小パッケージです。

## 再現範囲と限界

- **本パッケージで再現できること（CPUのみ・オフライン）**：サニタイズ済みの 2K dev-audit 数値出力から、主要効果量、対応あり出典内ブートストラップ 95% 信頼区間（4,000 回、`seed=174`）、2×2 交互作用恒等式、および検証図表を再計算・再生成します。
- **本パッケージで再現しないこと**：モデルの再学習、GPU 推論、チェックポイント読み込み、生コーパスからの完全追試は行いません。モデル重み、訓練データ、封印済み `select`/`Test` 分割、内部運用基盤は含みません。
- **実験条件の適用範囲**：60M 級looped Transformer（共有埋め込み実ユニークパラメータ数 48,259,649）、2K 文脈、4 出典 × 32 系列 = 128 dev-audit 系列、単一学習シードの範囲に限定されます。

## 動作確認済み環境

- **実測確認済み環境**：Windows 11 (x64)、Python 3.12.10、`numpy==2.5.5`、`pillow==13.0.0`、`pytest==9.2.0`（CPU のみ、`CUDA_VISIBLE_DEVICES=""`、`OMP_NUM_THREADS=1`、`OPENBLAS_NUM_THREADS=1`）。
- **Linux 環境**：本ソフトウェア版（`0.1.0`）では実機未計測のため、対応済み表記は実測済みの Windows 環境のみとしています（コード自体は標準ライブラリ + NumPy + Pillow のみで構成）。

## 再現手順（単一コマンド）

配布 ZIP を別の空ディレクトリに展開し、以下を実行してください：

```bash
python -m pip install -r requirements.txt
python -m reproduce --all
pytest -q
```

生成物（`outputs/` 配下）：
- `outputs/tables/*.csv`：再計算済み CSV 表
- `outputs/figures/*.{svg,png}`：色覚多様性配慮（Okabe-Ito）SVG / PNG 図表
- `outputs/reproduction_report.json`：全数値照合結果と再現区分レポート

## 再現区分と論文IDの対応

| 出力 | 論文ID | 再現区分 | 備考 |
| --- | --- | --- | --- |
| `tables/l3_interaction_recomputed.csv` | 4.2節 / 表4 | 既集計差分からの再計算 | `low=25.0%`・`high=37.5%` で `I = D_high - D_low = M_3 - M_2` を検証（Arm 3 `I=-0.0113498` / 差縮小 `24.6%`、Arm 5 `I=-0.0102168` / 差縮小 `22.9%`）。縮小率は保持率間 NLL 差 `M_2` に対する相対変化であり、総 NLL・メモリ・計算時間の削減率ではない。 |
| `tables/mixed_depth_2x2_recomputed.csv` | 図3（Core × Coda） | **128系列からの完全再計算** | 匿名化済み 128 系列行から `total`, `core`, `coda`, `interaction`, `sampling`, `block_gain`, `block_vs_f2` と 95% CI を独立再計算。 |
| `tables/granularity_recomputed.csv` | 図3（A8 符号反転） | **128系列からの完全再計算** | 実行可能混在（`A8`, `random`, ブロック `8/32/128`）と診断専用（`A8_ideal`, `oracle`, `oracle_ideal`）を区別して再計算。 |
| `tables/rotate_recomputed.csv` | 図4（ブロック幅） | **128系列からの完全再計算** | 4位相平均の `0.75*L2 + 0.25*L3` 超過損失（`B=1, 32, 128`）と相対縮小率（25.0% で `69.5%`、37.5% で `68.1%`；超過損失の相対変化のみ）を再計算。 |
| `tables/memory_only_summary.csv`・`figures/fig2_*.{svg,png}` | 図2 | 既報集計値の再描画 | 単位別系列データが非公開のため、既報の平均値・95% CI を検証・再描画（CI 再推定は行わない）。 |
| `tests/test_core.py` | 最小コア純粋関数 | 合成手計算・回帰試験 | 2×2 交互作用、厳密 `joint_oracle_dp`、因果 `OnlineQuota`、`paired_bootstrap`、符号反転・軸入替・率誤指定・欠損・重複・NaN・`M2=0`・分母不足の回帰試験。 |

## 符号・保持率規約

- 低保持 = `25.0%`、高保持 = `37.5%`（`100%` ではない）。
- `I = D_high - D_low = M_3 - M_2`。`I < 0` は低保持時に 3 周目利益が大きい部分的代替に整合する。
- 純履歴（`A8_ideal`）および `oracle` は**非実装の診断用参照**であり、斜線・破線で区別している。

## 著者・ライセンス・引用・DOI 構成

- **著者・連絡先**: `Scra1208`（`scra.s1208@gmail.com`／完全個人研究・所属・ORCIDなし）
- **ライセンス**:
  - ソースコード・テスト・パッケージ構成: **Apache-2.0**（`LICENSE`・`NOTICE` を参照）
  - 同梱サニタイズ済データ（`data/`）: **CC BY 4.0**（`https://creativecommons.org/licenses/by/4.0/`）
- **引用・DOI 連携**:
  - GitHub 画面の「Cite this repository」には `CITATION.cff`、Zenodo GitHub 連携には `.zenodo.json` を使用します（両方置くと Zenodo 側は `.zenodo.json` を優先するため内容を一致させています）。
  - 技術報告書 PDF（JA/EN）は別の Zenodo Publication/Report レコードとして公開予定であり、双方の DOI 発行後に `related_identifiers`（Report 側: `isSupplementedBy` / Software 側: `isSupplementTo`）で関連付けます。
- 詳細なファイル定義と符号規約は `data/DATA_DICTIONARY.md`、外部依存ライセンスは `THIRD_PARTY_NOTICES.md` を参照してください。
