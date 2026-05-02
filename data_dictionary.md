# Data Dictionary

Bangkok Crime Risk × Demographics × Temples — Big Data & AI Final Project.

This document describes every field in the four raw CSV files under `data/` and every derived field produced by `main.ipynb` and `with_temple.ipynb`.

---

## 1. Raw datasets

### 1.1 `data/bkk-crimerate.csv` — Risky / crime-prone spots in Bangkok

- **Rows:** 626 spot records
- **Encoding:** UTF-16 LE (read with `encoding="utf-16"`)
- **Grain:** one row per registered risk spot
- **Source:** Bangkok Metropolitan Administration risky-area registry (BE 2567–2568)

| # | Column | Type | Description | Example / Domain |
|---|--------|------|-------------|------------------|
| 1 | `id` | int | Sequential record ID. | 1, 2, … 626 |
| 2 | `AFiscalYeal` | int | Fiscal year of the record (Buddhist Era). | 2567, 2568 |
| 3 | `d_zone` | str (Thai) | Bangkok administrative zone (6 zones). | กรุงเทพกลาง, กรุงเทพใต้, กรุงเทพเหนือ, กรุงเทพตะวันออก, กรุงธนเหนือ, กรุงธนใต้ |
| 4 | `AreaDist` | str (Thai) | District (เขต) the spot belongs to. | คลองเตย, ดุสิต, … |
| 5 | `AName` | str | Free-text name / label of the spot. | "จุดกลับรถ ถนนเชื้อเพลิง" |
| 6 | `AType` | str | Land-ownership / management type. | สาธารณะ, เอกชน, ราชการ, รัฐวิสาหกิจ, ชุมชน, สวนสาธารณะ, ป้ายรถเมล์, เกาะกลาง, เกาะดินแดง, ที่ธรณีสงฆ์, อื่นๆ |
| 7 | `APoliceStation` | str | Responsible police station. | "สถานีตำรวจนครบาลทุ่งมหาเมฆ" |
| 8 | `ALatitude` | float | WGS-84 latitude. | 13.71358686 |
| 9 | `ALongitude` | float | WGS-84 longitude. | 100.5541363 |
| 10 | `AGroup` | str (Thai) | **Risk category** — the 7-class label used as the modelling target. | See AGroup table below. |
| 11 | `characteristics` | str | Free-text physical description of the spot. | "พื้นที่ใต้ (ด้านล่าง) สะพาน" |

**AGroup categories and severity weights** (defined in `main.ipynb`, Part b):

| Weight | `AGroup` (Thai) | English label |
|:------:|-----------------|---------------|
| 5 | แหล่งมั่วสุม | Loitering / hangout spots |
| 5 | จุดล่อแหลมต่อการเกิดอาชญากรรม | Crime-prone spots |
| 4 | จุดมืด จุดเปลี่ยว | Dark / isolated spots |
| 4 | จุดรกร้าง/พื้นที่ลักลอบทิ้งขยะ | Abandoned / illegal dumping |
| 3 | ประชากรหนาแน่น/พลุกพล่าน | Densely crowded / busy areas |
| 2 | โครงสร้างวัสดุชำรุดรอซ่อมแซม/ติดตั้งเพิ่ม | Damaged / unmaintained structures |
| 1 | จุดที่กำลังดำเนินการแก้ไขต่อการเกิดอุบัติเหตุ | Spots under remediation |

---

### 1.2 `data/pop_dense.csv` — District population & density

- **Rows:** 50 (one per Bangkok district)
- **Encoding:** UTF-16 LE
- **Grain:** one row per district

| # | Column (raw) | Renamed in notebook | Type | Description |
|---|--------------|---------------------|------|-------------|
| 1 | `ลำดับ` | — (dropped) | int | Row index 1–50. |
| 2 | `เขต` | `district` | str | District name (Thai). Join key. |
| 3 | `ประชากร (คน)` | `population` | int | Registered residents in the district. |
| 4 | `พื้นที่ (ตร.กม.)` | `area_km2` | float | District area in km². |
| 5 | `ความหนาแน่นของประชากรต่อพื้นที่` | `pop_density` | float | Persons per km² (= `population / area_km2`). |

---

### 1.3 `data/birth_death_migrate.csv` — Vital statistics by district & sex

- **Rows:** 51 (50 districts + a `รวมยอด` total row that is dropped during cleaning)
- **Encoding:** UTF-8
- **Grain:** one row per district (after total row removed)

| # | Column (raw) | Renamed | Type | Description |
|---|--------------|---------|------|-------------|
| 1 | `สำนักงานเขต` | `district` | str | District office name. Join key. |
| 2 | `การเกิด (Births)_ชาย (Male)` | `births_m` | int | Male births in the period. |
| 3 | `การเกิด (Births)_หญิง (Female)` | `births_f` | int | Female births. |
| 4 | `การตาย (Deaths)_ชาย (Male)` | `deaths_m` | int | Male deaths. |
| 5 | `การตาย (Deaths)_หญิง (Female)` | `deaths_f` | int | Female deaths. |
| 6 | `การย้ายเข้า (Registered-in)_ชาย (Male)` | `mig_in_m` | int | Male in-migrations. |
| 7 | `การย้ายเข้า (Registered-in)_หญิง (Female)` | `mig_in_f` | int | Female in-migrations. |
| 8 | `การย้ายออก (Registered-out)_ชาย (Male)` | `mig_out_m` | int | Male out-migrations. |
| 9 | `การย้ายออก (Registered-out)_หญิง (Female)` | `mig_out_f` | int | Female out-migrations. |

---

### 1.4 `data/temple_list.csv` — Bangkok / Thailand temple registry

- **Rows:** 1,844 records nationwide; 460 in Bangkok with usable coordinates
- **Encoding:** UTF-8
- **Grain:** one row per temple

| # | Column | Type | Description |
|---|--------|------|-------------|
| 1 | `c_district` | str | District in Thai with `เขต` prefix (e.g. `เขตคลองเตย`). |
| 2 | `temple_name` | str | Temple name. |
| 3 | `c_history` | str | Free-text historical narrative. |
| 4 | `c_Latitude` | float | WGS-84 latitude. May be missing. |
| 5 | `c_Longitude` | float | WGS-84 longitude. May be missing. |
| 6 | `c_address` | str | Postal address. |
| 7 | `c_phone_number` | str | Contact phone. |
| 8 | `abbot` | str | Abbot's name and ecclesiastical title. |
| 9 | `c_position` | str | Abbot's administrative position. |
| 10 | `churchwarden` | str | Lay churchwarden / temple steward. |
| 11 | `c_area` | str | Land area (mixed units — rai/ngan/wah). |
| 12 | `public_area` | str | Public-use area description. |
| 13 | `sect` | str | Buddhist sect. | `มหานิกาย`, `ธรรมยุติกนิกาย` |
| 14 | `ecclesiastical_district` | str | Sangha administrative district. |
| 15 | `type` | str | Temple administrative type (e.g. `วัดราษฎร์`, `พระอารามหลวง`). |
| 16 | `level` | str | Royal class / rank, if any. |
| 17 | `first_class_temple` | str | Set if a 1st-class royal temple. |
| 18 | `second_class_temple` | str | Set if a 2nd-class royal temple. |
| 19 | `third_class_temple` | str | Set if a 3rd-class royal temple. |
| 20 | `district` | str | District in Thai **without** `เขต` prefix. Join key with the other tables. |
| 21 | `province` | str | Province name. Filter `== 'กรุงเทพมหานคร'` to restrict to Bangkok. |

---

## 2. Derived / engineered fields

These columns are produced by the analysis notebooks. They are not present in the raw CSVs.

### 2.1 District-level demographic features (`main.ipynb`, Part a)

Built on the merged `pop` + `birth` table (`demo`, 50 districts).

| Column | Type | Formula | Notes |
|--------|------|---------|-------|
| `birth_rate` | float | `(births_m + births_f) / population` | Per-resident rate. |
| `death_rate` | float | `(deaths_m + deaths_f) / population` | Per-resident rate. |
| `migration_in_rate` | float | `(mig_in_m + mig_in_f) / population` | |
| `migration_out_rate` | float | `(mig_out_m + mig_out_f) / population` | |
| `net_migration_rate` | float | `migration_in_rate − migration_out_rate` | Positive = inflow. |

`FEATURES = ['pop_density', 'birth_rate', 'death_rate', 'migration_in_rate', 'migration_out_rate', 'net_migration_rate']` is the standard demographic feature vector used by every model.

### 2.2 District risk target (`main.ipynb`, Part b)

Built on `risky_area` aggregated to district level (`district_risk`, 50 districts).

| Column | Type | Formula | Notes |
|--------|------|---------|-------|
| `agroup_weight` | int | `AGROUP_WEIGHTS[AGroup]` | Per-spot severity weight 1–5. |
| `spot_count` | int | `count(id)` per district | Raw number of risk spots. |
| `raw_risk_score` | int | `sum(agroup_weight)` per district | Severity-weighted spot total. |
| `risk_score_per_10k` | float | `raw_risk_score / population × 10_000` | **Modelling target** (`TARGET_B`). Removes district-size bias. |

### 2.3 Per-AGroup count features (multi-output model)

| Column pattern | Type | Description |
|----------------|------|-------------|
| `count_<AGroup>` | int | Spot count of that AGroup category in the district. Seven such columns, one per AGroup. Target matrix for the multi-output ridge model. |

The English-label mapping used in plots:

```
AGROUP_LABELS_EN = ['Loitering (5)', 'Crime-prone (5)', 'Dark/Isolated (4)',
                    'Abandoned (4)', 'Crowded (3)', 'Damaged structure (2)',
                    'Being fixed (1)']
```

### 2.4 Temple features (`with_temple.ipynb`)

| Column | Grain | Type | Formula | Notes |
|--------|-------|------|---------|-------|
| `temple_count` | district | int | `bkk_temples.groupby('district').size()` | Raw count, **not** per-capita (per-capita would share the population denominator with the target and inflate correlation). Range 1–32. |
| `nearest_temple_m` | spot | float | `min(haversine to all Bangkok temples) × 111_000` | Distance from each risk spot to its nearest temple, in metres. |
| `mean_nearest_temple_m` | district | float | `risky_area.groupby('district')['nearest_temple_m'].mean()` | Mean spot-to-temple distance per district. |
| `agroup_en` | spot | str | Map of `AGroup` → English label | Used for grouped boxplots / ANOVA. |

`FEATURES_T2 = FEATURES + ['temple_count', 'mean_nearest_temple_m']` is the extended feature set for the temple-augmented model.

---

## 3. Join keys & reference notes

- **Primary join key across all district-level tables:** `district` (Thai, no `เขต` prefix). `temple_list.district` is already in this form; `bkk-crimerate.AreaDist` and `pop_dense.เขต` follow the same convention; `birth_death_migrate.สำนักงานเขต` is stripped and the `รวมยอด` total row is removed.
- **Bangkok filter for temples:** `temple_list['province'] == 'กรุงเทพมหานคร'` reduces 1,844 → 460 rows that have coordinates.
- **Coordinate system:** WGS-84 decimal degrees throughout. Distances approximated by `degrees × 111_000 m`.
- **Target variable:** `risk_score_per_10k` (district level) for regression; the 7 `count_<AGroup>` columns for multi-output regression.
- **Feature definitions are authoritative in code:** see the `FEATURES` and `AGROUP_WEIGHTS` constants in `main.ipynb`.
