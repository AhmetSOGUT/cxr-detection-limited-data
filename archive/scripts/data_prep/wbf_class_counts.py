import pandas as pd

CSV_ORIG = "train.csv"
CSV_WBF  = "train_wbf_optimized.csv"

def detect_name_col(df):
    name_candidates = [
        "class_name", "name", "label_name",
        "category_name", "disease", "finding"
    ]
    lower_map = {c.lower(): c for c in df.columns}
    for k in name_candidates:
        if k in lower_map:
            return lower_map[k]
    return None

def detect_id_col(df):
    id_candidates = [
        "class_id", "cls", "class", "label", "category_id"
    ]
    lower_map = {c.lower(): c for c in df.columns}
    for k in id_candidates:
        if k in lower_map:
            return lower_map[k]
    return None

def class_counts(csv_path):
    df = pd.read_csv(csv_path)

    name_col = detect_name_col(df)
    id_col   = detect_id_col(df)

    # 🔹 Eğer direkt isim varsa → onu kullan
    if name_col is not None:
        return df[name_col].value_counts().sort_index()

    # 🔹 Eğer sadece id varsa → hata verelim (isim yok)
    raise ValueError(
        f"{csv_path} içinde sınıf ismi kolonu bulunamadı. "
        f"Bulunan kolonlar: {list(df.columns)}"
    )

# --- Hesapla ---
c_before = class_counts(CSV_ORIG)
c_after  = class_counts(CSV_WBF)

report = pd.DataFrame({
    "Before": c_before,
    "After":  c_after
}).fillna(0).astype(int)

report["Delta"] = report["After"] - report["Before"]
report["Change_%"] = report.apply(
    lambda r: (r["Delta"] / r["Before"] * 100) if r["Before"] != 0 else None,
    axis=1
)

# En çok değişen sınıflar üstte
report = report.sort_values("Delta", key=abs, ascending=False)

print("\n=== Sınıf isimlerine göre WBF değişimi ===\n")
print(report.to_string())

print("\n=== Toplam ===")
print("Before:", report["Before"].sum())
print("After :", report["After"].sum())
print("Delta :", report["Delta"].sum())
