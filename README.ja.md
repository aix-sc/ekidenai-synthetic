# EKIDEN.AI 合成ランナーデータセット

[English](README.md)

**架空のランナー100人**の1年分の練習データです。練習の記録、ラップ、時計の1秒ごとの記録（速度、心拍、ケイデンス、高度、パワー、気温、勾配）、レース、睡眠、安静時心拍とHRV、体重を含みます。データマイニングの授業や、実データで試す前の分析の練習に使うために作りました。

- **実在の人は含まれていません。** すべての値は [`ekidenai_synthetic/generator.py`](ekidenai_synthetic/generator.py) の規則で作っています。実在の選手の記録を読み込んだりコピーしたりしていません。
- **EKIDEN.AI の研究用データセット（BigQuery の `ekidenai_research`）と同じテーブル名・列名です。** ここで書いたクエリは、実データへのアクセス権がある人なら、そのまま実データでも動きます。
- **各選手には隠れた「本当の値」があります**（有酸素能力、持久力、最大心拍と安静時心拍、暑さへの弱さ）。見えるデータはすべて、この値から誤差を加えて作っています。本当の値は公開していないので、演習の採点に使えます。

| | |
| --- | --- |
| 選手 | 100人（`S0001` … `S0100`） |
| 期間 | 2025-12-01〜2026-11-30（現地の日付。`start_time` は UTC） |
| 行数 | 練習 20,614 · FIT のあるラン 19,199 · ラップ 230,770 · 1秒ごとの記録 7,260万 · レース 376 |
| 大きさ | Parquet で約730 MB |
| 版 | 1.0.0 |

## データの入手

**サンプル（このリポジトリ内）：** [`sample/`](sample) に、選手10人分の全テーブルがあります。`fit_records` は2026年1月分だけです（5 MB）。

**全データ：** [最新のリリース](https://github.com/aix-sc/ekidenai-synthetic/releases/latest) から、`tables.zip`（`fit_records` 以外の全テーブル）と、月ごとの `fit_records_YYYY-MM.parquet` をダウンロードしてください。

**自分で作る：** 生成スクリプトは、同じシードなら同じデータを作ります。公開しているデータセットは非公開のシードで作ったので、その本当の値は再現できません。練習用に、自分のデータセット（本当の値の `_truth.parquet` 付き）を作れます。

```sh
pip install -e .
python -m ekidenai_synthetic --out data --athletes 100 --seed 42
```

## 使い始める

pandas：

```python
import pandas as pd
runs = pd.read_parquet("sample/fit_sessions.parquet")
runs.groupby("menu_id")[["distance_m", "avg_pace", "avg_hr", "decoupling"]].median()
```

DuckDB（月ごとのファイルを1つのテーブルとして読む）：

```sql
SELECT athlete_id, COUNT(DISTINCT activity_id) AS runs, AVG(hr) AS avg_hr
FROM 'fit_records/*.parquet'
WHERE speed BETWEEN 2.5 AND 3.0
GROUP BY athlete_id ORDER BY runs DESC;
```

BigQuery：[`scripts/load_bigquery.sh`](scripts/load_bigquery.sh) で、リリースのファイルをデータセットに読み込めます。`fit_records` は `start_time` の月で分割します。

## テーブル

`athlete_id` は全テーブルにあります。FIT から作ったテーブルには `activity_id` と `start_time`（UTC。ランの開始時刻で、1つのランの全行で同じ）もあります。

| テーブル | 1行の単位 | 主な列 |
| --- | --- | --- |
| `athletes` | 選手 | gender, birth_year, height_cm, weight_kg, country, watch_manufacturer, training_frequency, `pb_5k_sec` `pb_10k_sec` `pb_half_sec` `pb_full_sec`（自己申告）, goals (event, record_sec), past_races (year, record_sec) |
| `activities` | 練習（ランと一部の他の運動） | type, start_time, distance_m, elapsed_s, moving_s, avg_speed (m/s), avg_hr, max_hr, avg_cadence, calories, vdot_intensity, hr_tss, is_hard_workout, is_long_run, perceived_effort (1–10), mood (1–5) |
| `fit_sessions` | FIT のあるラン | distance_m, duration_s, avg_pace (秒/km), avg_hr, shape（`continuous` か `intervals`）, reps, rep_distance_m, rep_duration_s, recovery_duration_s, rep_pace, decoupling, efficiency_factor, fade_index, menu_id, menu_label, manufacturer, product |
| `fit_laps` | ラップ | lap_index, start_sec, end_sec, distance_m, duration_s, avg_pace, avg_hr, trigger（`distance` か `manual`）, step_index, intensity（`warmup`, `active`, `rest`, `cooldown`） |
| `fit_records` | ランの1秒 | t（開始からの秒）, dist_m, speed (m/s), hr, cadence (spm), alt_m, power_w（一部の選手のみ）, temp_c, grade_pct |
| `events` | レース | start_at, distance（`5000M`, `10000M`, `HALF_MARATHON`, `FULL_MARATHON`）, distance_m, target_sec, result, activity_id（レースだったラン） |
| `sleeps` | 1晩 | measured_at, date_local, duration_s, deep_s, light_s, rem_s, awake_s, quality (0–100) |
| `hr_metrics` | 朝 | resting_hr, hrv, max_hr, hr_reserve, threshold_hr |
| `body_comps` | 体重測定（選手の3分の1） | weight_g, body_fat_pct, bmi |

研究用データセットにあってここでは常に空の列も、スキーマを合わせるために残しています（`fingerprint`, `event_id`, `common_race_id` など）。研究用データセットのうち、`daily_summaries`, `reports`, `user_metrics`, `activity_splits` の各テーブルと、`fit_records` の gct_ms, vo_mm, GPS 由来の gps_dist_m, gps_speed, turn_deg は含めていません。

### 定義

- `avg_pace`：1 km あたりの秒数。
- `decoupling`（%）：20分以上の連続走で、前半の「心拍1拍あたりの速度」から後半の値を引き、前半の値に対する割合にしたもの。正の値は、後半に効率が落ちたことを意味します。
- `efficiency_factor`：速度（m/分）÷ 平均心拍。
- `fade_index`（%）：インターバル（3本以上）で、最後の3分の1の本数のペースを、最初の3分の1と比べたもの。正の値は、後半の本数が遅くなったことを意味します。
- `temp_c`：時計の温度。気温に近い値から始まり、手首で時計が温まると気温より数度高くなります。

## データの中身

パターンを見つけて説明できるように、生成スクリプトは単純で、文書化した規則に従っています。

- **走力：** レースのタイムは、各選手の本当の VDOT から、Daniels と Gilbert の VDOT の式で決まります。距離の長いレースほど、持久力が低いほど、暑い日ほど、VDOT の予測より遅くなります。
- **心拍：** 運動の強さ（心拍予備量の割合）で決まり、走っている間に上がっていきます（ドリフト。持久力が低いほど、暑い日ほど、睡眠が短い翌日ほど大きい）。変化には25秒の遅れがあります。
- **練習：** 選手ごとに週の距離と回数があり、ジョグ、ロング走、インターバル、テンポ走で週を組みます。休みの期間や、レース前の軽い週もあります。
- **回復：** 練習のきつい日や睡眠の短い夜のあとは、安静時心拍が上がり、HRV が下がります。
- **わざと入れたデータの問題：** 心拍がケイデンスを拾ってしまう区間や、心拍が途切れる区間があります。自己申告のベストタイムには入力ミス（分を時間として入力）や、空欄が多くあります。

## 演習の例

1. 5 km のレースから各選手のマラソンのタイムを予測し、VDOT と比べる。
2. decoupling と fade index から各選手の持久力を推定する。先に気温の影響を取り除く。
3. 心拍がケイデンスを拾っている記録と、入力ミスのあるベストタイムを見つける。
4. `fit_records` だけから練習の種類（ジョグ、ロング走、テンポ走、インターバル、レース）を分類し、`menu_id` と照らし合わせる。
5. 練習の傾向で選手をクラスタリングし、各クラスタの特徴を説明する。
6. 睡眠が短いと、翌日の安静時心拍、HRV、主観的なきつさ、気分は変わるか。

教員の方へ：演習1〜3の採点に使う、公開データセットの本当の値は、管理者にお問い合わせください。

## ライセンスと出典

- コード：[MIT](LICENSE)
- データ（`sample/` とリリースのファイル）：[CC BY-NC 4.0](DATA_LICENSE.md)。出典を示せば、非営利の目的で使えます。

出典の書き方：*EKIDEN.AI Synthetic Runner Dataset v1.0.0, AIx Inc. (EKIDEN.AI), 2026. Fictional data; contains no real athletes.*

お問い合わせ：[AIx](https://aix.sc/)
