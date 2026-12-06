"""Figures for the report and slides (results/figures/*.png) + SHAP importance table."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "results" / "figures"
FIG.mkdir(parents=True, exist_ok=True)

for f in font_manager.findSystemFonts():
    if "NotoSansCJK-Regular" in f or "NotoSansCJKkr-Regular" in f:
        font_manager.fontManager.addfont(f)
plt.rcParams.update({
    "font.family": "Noto Sans CJK JP", "axes.unicode_minus": False,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#999999", "axes.labelcolor": "#191919", "text.color": "#191919",
    "xtick.color": "#666666", "ytick.color": "#666666", "axes.grid": True,
    "grid.color": "#e6e6e6", "grid.linewidth": 0.8, "axes.axisbelow": True,
    "font.size": 11, "axes.titlesize": 13, "axes.titleweight": "bold", "figure.dpi": 150,
})
S1, S2, S3, MUTED = "#257de0", "#f47230", "#00b894", "#b3b3b3"
TEXT2 = "#666666"

TYPE_KO = {
    "purpose": "목적", "mood": "심경", "claim": "주장", "implication": "함축 의미", "gist": "요지",
    "topic": "주제", "title": "제목", "graph": "도표", "detail_bio": "내용 일치", "notice": "안내문",
    "grammar": "어법", "vocabulary": "어휘", "blank": "빈칸", "irrelevant": "무관한 문장",
    "order": "순서", "insertion": "문장 삽입", "summary": "요약", "long_title": "장문 제목",
    "long_vocab": "장문 어휘", "long_order": "장문 순서", "long_reference": "지칭", "long_detail": "장문 내용",
}
FEAT_KO = {
    "word_count": "단어 수", "mean_sentence_length_words": "평균 문장 길이", "max_sentence_length_words": "최장 문장 길이",
    "type_token_ratio": "TTR", "mattr_50": "MATTR", "mean_word_length_chars": "평균 단어 길이",
    "long_word_ratio_7plus": "7자 이상 단어 비율", "syllables_per_word": "단어당 음절",
    "polysyllable_ratio_3plus": "3음절 이상 비율", "flesch_reading_ease": "FRE", "fk_grade_level": "FKGL",
    "mean_zipf": "평균 어휘 빈도", "rare_word_ratio_zipf_lt4": "저빈도 어휘 비율",
    "subordinators_per_sentence": "문장당 종속 접속어", "option_mean_words": "선택지 길이",
    "dep_clauses_per_sentence": "문장당 종속절", "mean_dependency_distance": "평균 의존 거리",
    "mean_parse_depth": "구문 트리 깊이", "passive_sentence_ratio": "수동태 문장 비율",
    "lexical_density": "어휘 밀도", "points": "배점(3점)", "item_type": "문항 유형",
}


def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIG / name, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def fig_top15_by_item(df):
    g = df.groupby("item_no").in_top15.mean() * 100
    fig, ax = plt.subplots(figsize=(10, 3.6))
    colors = [S1 if v >= 50 else MUTED for v in g.values]
    ax.bar(g.index, g.values, color=colors, width=0.72, edgecolor="white", linewidth=1)
    ax.set_xticks(g.index)
    ax.set_ylim(0, 122)
    ax.set_ylabel("오답률 TOP15에 든 비율 (%)")
    ax.set_xlabel("문항 번호 (24회 시험)")
    ax.set_title("문항 번호(=유형)만 알아도 고오답 문항이 대부분 정해진다")
    for x, lab in [(19.5, "대의·세부\n(18~28)"), (32.5, "빈칸·간접쓰기\n(31~39)"), (43.5, "장문\n(41~45)")]:
        ax.text(x, 121, lab, ha="center", va="top", fontsize=9, color=TEXT2)
    save(fig, "fig1_top15_by_item.png")


def fig_wrong_rate_by_type(df):
    t = df[df.in_top15 == 1].copy()
    t["유형"] = t.item_type.map(TYPE_KO)
    order = t.groupby("유형").wrong_rate.median().sort_values().index
    order = [o for o in order if (t["유형"] == o).sum() >= 3]
    fig, ax = plt.subplots(figsize=(7.5, 5))
    rng = np.random.default_rng(0)
    for i, o in enumerate(order):
        v = t[t["유형"] == o].wrong_rate.values
        ax.scatter(v, i + rng.uniform(-0.18, 0.18, len(v)), s=18, color=S1, alpha=0.75, edgecolor="white", linewidth=0.6)
        ax.plot([np.median(v)] * 2, [i - 0.3, i + 0.3], color="#191919", linewidth=2)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([f"{o} (n={(t['유형'] == o).sum()})" for o in order])
    ax.set_xlabel("EBSi 오답률 (%) · 검은 선 = 중앙값")
    ax.set_title("오답률이 공개된 356문항의 유형별 분포")
    save(fig, "fig2_wrong_rate_by_type.png")


def fig_model_comparison(res):
    r = res[res.validation == "leave_one_exam_out"]
    label = {"BASELINE": "기준(평균)", "TEXT": "텍스트만", "TYPE": "유형+배점", "ALL": "유형+배점+텍스트", "LITE": "데모 모델(LITE)"}
    order = ["BASELINE", "TEXT", "TYPE", "ALL", "LITE"]
    a = r[(r.task == "A_top15") & (r.model.isin(["baseline", "logit"]))].set_index("features").loc[order]
    b = r[(r.task == "B_wrong_rate") & (r.model.isin(["baseline", "ridge"]))].set_index("features").loc[order]
    for data, col, title, xl, name, lim in [
        (a, "auc", "과제 A · 고오답(TOP15) 분류  —  AUC (높을수록 좋음)", "AUC", "fig3a_auc.png", (0.4, 1.0)),
        (b, "mae", "과제 B · 오답률 회귀  —  MAE (낮을수록 좋음)", "평균 절대 오차 (%p)", "fig3b_mae.png", (0, 10.5)),
    ]:
        fig, ax = plt.subplots(figsize=(7, 3.2))
        y = np.arange(len(order))[::-1]
        cols = [MUTED, S2, S1, S1, S3]
        ax.barh(y, data[col].values, color=cols, height=0.62, edgecolor="white")
        ax.set_yticks(y)
        ax.set_yticklabels([label[o] for o in order])
        ax.set_xlim(*lim)
        ax.set_xlabel(xl)
        for yi, v in zip(y, data[col].values):
            ax.text(v + (lim[1] - lim[0]) * 0.01, yi, f"{v:.3f}" if col == "auc" else f"{v:.2f}", va="center", fontsize=10, color="#191919")
        ax.set_title(title, fontsize=12)
        ax.grid(axis="y", visible=False)
        save(fig, name)


def shap_importance(df):
    import shap
    from sklearn.ensemble import RandomForestRegressor
    from model import TEXT
    rated = df[df.in_top15 == 1].copy()
    X = pd.get_dummies(rated[["item_type"]], prefix="type").astype(float)
    X = pd.concat([X, rated[["points"] + TEXT].reset_index(drop=True).set_index(X.index)], axis=1)
    m = RandomForestRegressor(n_estimators=500, min_samples_leaf=5, random_state=42, n_jobs=-1).fit(X, rated.wrong_rate)
    sv = shap.TreeExplainer(m).shap_values(X)
    imp = pd.Series(np.abs(sv).mean(0), index=X.columns)
    grouped = {"item_type": imp[[c for c in X.columns if c.startswith("type_")]].sum()}
    grouped.update({c: imp[c] for c in ["points"] + TEXT})
    g = pd.Series(grouped).sort_values(ascending=False)
    g.rename("mean_abs_shap_pct_point").to_csv(ROOT / "results" / "shap_importance_regression.csv")
    top = g.head(10)[::-1]
    fig, ax = plt.subplots(figsize=(7, 4))
    cols = [S1 if k in ("item_type", "points") else S2 for k in top.index]
    ax.barh([FEAT_KO[k] for k in top.index], top.values, color=cols, height=0.62, edgecolor="white")
    ax.set_xlabel("평균 |SHAP| (오답률 %p에 대한 기여)")
    ax.set_title("무엇이 오답률 예측을 움직이는가 (랜덤 포레스트, 356문항)", fontsize=12)
    ax.grid(axis="y", visible=False)
    ax.text(0.98, 0.04, "파랑 = 유형·배점   주황 = 지문 텍스트 특성", transform=ax.transAxes, ha="right", fontsize=9, color=TEXT2)
    save(fig, "fig4_shap_importance.png")
    return g


def fig_year_trend(exam):
    for col, title, yl, name in [
        ("word_count", "지문 길이는 2027학년도에 가장 길었다", "시험별 평균 단어 수", "fig5a_trend_words.png"),
        ("top15_mean_wr", "시험 난도(TOP15 평균 오답률)는 일정한 추세가 없다", "TOP15 평균 오답률 (%)", "fig5b_trend_wrong.png"),
    ]:
        fig, ax = plt.subplots(figsize=(7, 3.4))
        for typ, mk in [("6월모평", "o"), ("9월모평", "s"), ("수능", "D")]:
            s = exam[exam.exam_type == typ]
            ax.scatter(s.academic_year, s[col], marker=mk, s=40, color={"6월모평": S3, "9월모평": S2, "수능": S1}[typ],
                       edgecolor="white", linewidth=0.8, label=typ, zorder=3)
        m = exam.groupby("academic_year")[col].mean()
        ax.plot(m.index, m.values, color="#191919", linewidth=2, label="학년도 평균", zorder=2)
        ax.set_xticks(m.index)
        ax.set_xlabel("학년도")
        ax.set_ylabel(yl)
        ax.set_title(title, fontsize=12)
        ax.legend(frameon=False, ncol=4, fontsize=9, loc="upper left", bbox_to_anchor=(0, -0.22))
        save(fig, name)


# KICE official grade-1 (raw score >= 90) ratios, as reported in news coverage (sources in docs/data_sources.md)
GRADE1 = {"2020_CSAT": 7.43, "2021_CSAT": 12.66, "2022_CSAT": 6.25, "2023_CSAT": 7.83, "2024_CSAT": 4.71,
          "2025_CSAT": 6.22, "2026_CSAT": 3.11, "2027_M06": 4.13, "2027_M09": 15.54, "2026_M06": 19.10,
          "2026_M09": 4.50, "2025_M06": 1.47, "2023_M09": 15.97}


def fig_label_validation(exam):
    from scipy.stats import spearmanr
    e = exam.set_index("exam_id")
    ids = list(GRADE1)
    x = [GRADE1[i] for i in ids]
    y = [e.loc[i, "top15_mean_wr"] for i in ids]
    rho, p = spearmanr(x, y)
    pd.DataFrame({"exam_id": ids, "grade1_ratio_pct": x, "ebsi_top15_mean_wrong_rate": y}).to_csv(
        ROOT / "results" / "label_validation.csv", index=False)
    fig, ax = plt.subplots(figsize=(8.6, 3.7))
    for typ, mk, col in [("CSAT", "D", S1), ("M06", "o", S3), ("M09", "s", S2)]:
        xs = [GRADE1[i] for i in ids if i.endswith(typ)]
        ys = [e.loc[i, "top15_mean_wr"] for i in ids if i.endswith(typ)]
        ax.scatter(xs, ys, marker=mk, s=55, color=col, edgecolor="white", linewidth=1, zorder=3,
                   label={"CSAT": "수능", "M06": "6월 모평", "M09": "9월 모평"}[typ])
    for xi, yi, k in zip(x, y, ids):
        yr, t = k.split("_")
        off, ha = {"2027_M06": ((-6, 5), "right"), "2022_CSAT": ((6, -11), "left")}.get(k, ((5, 4), "left"))
        ax.annotate(f"{yr[2:]} {'수능' if t == 'CSAT' else t[1:].lstrip('0') + '월'}", (xi, yi), textcoords="offset points",
                    xytext=off, ha=ha, fontsize=8, color=TEXT2)
    ax.set_xlabel("영어 1등급 비율 (%) · 평가원 채점 결과")
    ax.set_ylabel("EBSi TOP15 평균 오답률 (%)")
    ax.set_title(f"EBSi 오답률은 실제 시험 난도를 따라간다\n(스피어만 ρ = {rho:.2f}, n = {len(ids)}, p < 0.001)", fontsize=12)
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    save(fig, "fig6_label_validation.png")
    return rho, p


def fig_confound(df):
    u = df.drop_duplicates(["exam_id", "word_count", "flesch_reading_ease"]).copy()
    grp = {"대의": "대의 파악", "세부": "세부 정보", "함축": "함축 의미", "어법어휘": "어법·어휘",
           "빈칸": "빈칸", "간접쓰기": "순서·삽입·무관", "요약": "요약", "장문": "장문"}
    u["군"] = u.type_group.map(grp)
    share = df.groupby("type_group").in_top15.mean()
    order = share.sort_values().index
    fig, ax = plt.subplots(figsize=(8.6, 3.9))
    for i, gname in enumerate(order):
        v = u[u.type_group == gname].flesch_reading_ease.values
        ax.boxplot(v, positions=[i], widths=0.55, vert=False, patch_artist=True, showfliers=False,
                   boxprops=dict(facecolor="#d6e6fa", edgecolor=S1), medianprops=dict(color="#191919", linewidth=2),
                   whiskerprops=dict(color=S1), capprops=dict(color=S1))
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([f"{grp[g]} · TOP15 {share[g]*100:.0f}%" for g in order])
    ax.set_xlabel("Flesch Reading Ease (낮을수록 읽기 어려움)")
    ax.set_title("고오답 유형(빈칸·요약·어법·순서)은 지문 FRE도 낮은 편\n→ 텍스트 특성의 예측력 상당 부분은 '유형' 정보", fontsize=12)
    ax.grid(axis="y", visible=False)
    save(fig, "fig7_type_confound.png")


if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(ROOT / "src"))
    df = pd.read_csv(ROOT / "data/processed/item_features.csv")
    res = pd.read_csv(ROOT / "results/model_comparison.csv")
    exam = pd.read_csv(ROOT / "results/exam_level_summary.csv")
    fig_top15_by_item(df)
    fig_wrong_rate_by_type(df)
    fig_model_comparison(res)
    print(shap_importance(df).round(3).to_string())
    fig_year_trend(exam)
    print("label validation", fig_label_validation(exam))
    fig_confound(df)
    print(sorted(p.name for p in FIG.glob("*.png")))
