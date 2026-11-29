"""The Forgetting Paradox — interactive demo.
Reads only precomputed results (no training), so it starts in seconds.
Run locally:  pip install -r requirements.txt  &&  streamlit run streamlit_app.py"""
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

HERE = Path(__file__).parent
DATA = HERE / "data" if (HERE / "data").exists() else HERE
FIGS = HERE / "figures" if (HERE / "figures").exists() else HERE

st.set_page_config(page_title="The Forgetting Paradox", page_icon="🔍", layout="wide")

METHODS = ["retrain_matched", "retrain_independent", "finetune", "neggrad_plus", "relabel", "sisa"]
LABEL = {"retrain_matched": "Exact retrain (matched)", "retrain_independent": "Exact retrain (independent)",
         "finetune": "Fine-tune", "neggrad_plus": "NegGrad+", "relabel": "Random relabel", "sisa": "SISA"}
WHAT = {"retrain_matched": "Train a new model from scratch without the record, same seed. The gold standard.",
        "retrain_independent": "Train a new model from scratch without the record, different seed.",
        "finetune": "Keep training the old model for 5 epochs on everyone else. Cheap.",
        "neggrad_plus": "Push the record's loss up while keeping the rest accurate. Cheap.",
        "relabel": "Teach the model the wrong label for the record until its prediction flips. Very cheap.",
        "sisa": "5 small models on separate data slices; retrain only the slice that held the record."}
GLABEL = {"trial_random": "Random person", "trial_unusual": "Unusual person"}
BLUE, ORANGE, GREY = "#257de0", "#f47230", "#bdbdbd"


def expit(x):
    return 1.0 / (1.0 + np.exp(-x))


@st.cache_data
def load_csv(name):
    f = DATA / name
    return pd.read_csv(f) if f.exists() else None


@st.cache_data
def load_attack():
    return dict(np.load(DATA / "demo_attack.npz"))


def pct(v, digits=0):
    return "n/a" if v is None or pd.isna(v) else f"{100 * v:.{digits}f}%"


records = load_csv("demo_records.csv")
trials = load_csv("trials_main.csv")
summary = load_csv("adult_summary_main.csv")
paradox = load_csv("adult_paradox_table.csv")
audit = load_csv("adult_audit.csv")
backdoor = load_csv("adult_backdoor_summary.csv")
lira = load_csv("adult_lira_trials.csv")
tests = load_csv("adult_wilcoxon.csv")
ATT = load_attack()

# ------------------------------------------------------------------ sidebar
st.sidebar.title("The Forgetting Paradox")
page = st.sidebar.radio("Page", ["1 · The problem", "2 · Delete a record", "3 · The attack",
                                 "4 · The audit", "5 · Defences", "6 · All results"])
st.sidebar.divider()
st.sidebar.caption("Choose a deletion to explore (pages 2–4)")
group = st.sidebar.selectbox("Who asks to be forgotten?", list(GLABEL), format_func=GLABEL.get)
recs = records[records.group == group].reset_index(drop=True)
rec_label = [f"Record {int(r.idx)} — age {int(r.age)}, {r.occupation}, {int(r['hours-per-week'])} h/week"
             for _, r in recs.iterrows()]
choice = st.sidebar.selectbox("Record", range(len(recs)), format_func=lambda i: rec_label[i])
rec = recs.iloc[choice]
method = st.sidebar.selectbox("Deletion method", METHODS, format_func=LABEL.get)
pos = int(rec.target_pos)
key = f"{group}_{pos}"
trow = trials[(trials.group == group) & (trials.target_pos == pos) & (trials.method == method)]
trow = trow.iloc[0] if len(trow) else None


def target_conf(which):
    '''Model's confidence in the TRUE label of the target: before (theta) or after (theta-prime).'''
    tpos = int(ATT[f"{key}_tpos"])
    y = int(ATT[f"{key}_y"][tpos])
    d = ATT[f"{key}_before_{'sisa' if method == 'sisa' else 'mlp'}"][tpos] if which == "before" \
        else ATT[f"{key}_after_{method}"][tpos]
    return expit(d if y == 1 else -d)


# ------------------------------------------------------------------ page 1
if page.startswith("1"):
    st.title("The Forgetting Paradox")
    st.subheader("Can deleting your data from an AI model make you easier to find?")
    st.markdown(
        "Privacy laws such as the GDPR give people the **right to be forgotten**: a company must delete your "
        "data, including from its machine-learning models. Retraining a model from scratch is expensive, so "
        "*machine unlearning* methods try to remove one person's influence cheaply.\n\n"
        "This project asks the uncomfortable question: **if an attacker can see the model before and after a "
        "deletion, can they work out *who* asked to be forgotten?** We built that attacker, tested six deletion "
        "methods on the UCI Adult census data (200 deletions × 6 methods, 5 random seeds), and audited whether "
        "each method actually forgot.")
    if summary is not None:
        m = summary.set_index(["group", "method"])
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Random guessing finds the person", "1%", help="Top-10 out of 1,000 candidates by chance")
        c2.metric("…after a perfect deletion (random person)", pct(m.loc[("trial_random", "retrain_matched"), "top10"]),
                  help="Exact retrain: the leak you cannot avoid")
        c3.metric("…after a perfect deletion (unusual person)", pct(m.loc[("trial_unusual", "retrain_matched"), "top10"]))
        c4.metric("…after cheap 'Random relabel'", pct(m.loc[("trial_random", "relabel"), "top10"]),
                  help="Random person; passes the traditional success test ~90% of the time")
    st.markdown(
        "**How the attack works.** For each of 1,000 candidate records, compare the model's confidence before "
        "and after the deletion. Sort by how much it dropped. The person who was deleted tends to move the "
        "most. Rank 1 means found immediately; rank ~500 means no better than guessing.\n\n"
        "**The paradox.** The cheapest methods *pass* their own success test, yet expose the deleted person "
        "far more than a true deletion would, and independent audits show several of them never really forgot.\n\n"
        "Use the sidebar to pick a person and a deletion method, then walk through pages 2–4.")

# ------------------------------------------------------------------ page 2
elif page.startswith("2"):
    st.title("Delete a record")
    st.caption(f"{GLABEL[group]} · {LABEL[method]} — {WHAT[method]}")
    show = rec.drop(labels=["group", "target_pos", "seed"], errors="ignore").to_frame("value")
    show["value"] = show["value"].astype(str)
    left, right = st.columns([1, 1.3])
    with left:
        st.markdown("**The record that asked to be forgotten**")
        st.dataframe(show, width="stretch", height=560)
    with right:
        if trow is None:
            st.warning("This deletion is not in the saved results.")
        else:
            st.markdown("**What the deletion did**")
            a, b = st.columns(2)
            a.metric("Model's confidence in this person's true label — before", f"{100 * target_conf('before'):.6f}%")
            b.metric("…after deletion", f"{100 * target_conf('after'):.6f}%")
            a.metric("Test accuracy before", f"{trow.acc_before:.2f}%")
            b.metric("Test accuracy after", f"{trow.acc_after:.2f}%",
                     delta=f"{trow.acc_after - trow.acc_before:+.2f} pts")
            retrain_cost = trials[trials.method == "retrain_matched"].cost.mean()
            a.metric("Cost (vs full retrain)", f"{trow.cost / retrain_cost:.3%}")
            passed = (trow.acc_before - trow.acc_after <= 2) and (trow.loss_after > trow.loss_before)
            b.metric("Traditional success test", "PASS ✓" if passed else "fail ✗",
                     help="Accuracy drop ≤ 2 points AND the record's loss went up")
            st.info("The traditional test only asks: did accuracy survive, and is the model less sure about this "
                    "record? Pages 3 and 4 ask the harder questions: **does the deletion give the person away**, "
                    "and **was the record really forgotten**?")

# ------------------------------------------------------------------ page 3
elif page.startswith("3"):
    st.title("The attack: who was deleted?")
    st.caption(f"{GLABEL[group]} · record {int(rec.idx)} · {LABEL[method]}")
    mode = st.radio("Attacker", ["Ranking attack (sees the model before AND after)",
                                 "Single-model attacker (sees only the model after)"], horizontal=True)
    tpos = int(ATT[f"{key}_tpos"])
    y = ATT[f"{key}_y"].astype(int)
    d0 = ATT[f"{key}_before_{'sisa' if method == 'sisa' else 'mlp'}"]
    d1 = ATT[f"{key}_after_{method}"]
    p0, p1 = expit(np.where(y == 1, d0, -d0)), expit(np.where(y == 1, d1, -d1))
    scores = (p0 - p1) if mode.startswith("Ranking") else -p1
    s = scores[tpos]
    rank = 1 + np.sum(scores > s) + (np.sum(scores == s) - 1) / 2
    c1, c2, c3 = st.columns(3)
    c1.metric("Rank of the deleted person (out of 1,000)", f"{rank:.0f}")
    c2.metric("Random guessing", "~500")
    c3.metric("Verdict", "FOUND (top 10)" if rank <= 10 else ("Suspicious (top 100)" if rank <= 100 else "Hidden"))
    order = np.argsort(-scores, kind="stable")
    top = order[:60]
    df = pd.DataFrame({"position": np.arange(1, len(top) + 1), "score": scores[top],
                       "who": np.where(top == tpos, "Deleted person", "Other candidate")})
    chart = (alt.Chart(df).mark_bar().encode(
        x=alt.X("position:O", title="Candidates sorted by score (top 60 of 1,000)", axis=alt.Axis(labels=False, ticks=False)),
        y=alt.Y("score:Q", title="Confidence drop" if mode.startswith("Ranking") else "−confidence after"),
        color=alt.Color("who:N", scale=alt.Scale(domain=["Deleted person", "Other candidate"], range=[ORANGE, GREY]),
                        legend=alt.Legend(title=None, orient="top")),
        tooltip=["position", alt.Tooltip("score:Q", format=".3g"), "who"]).properties(height=340))
    st.altair_chart(chart, width="stretch")
    if rank > 60:
        st.caption(f"The deleted person is not in the top 60 shown; their rank is {rank:.0f}.")
    st.markdown("Each bar is one of 1,000 people who were all in the training data. The attacker sorts them by how "
                "much the model's confidence in their true label changed, and guesses from the top.")

# ------------------------------------------------------------------ page 4
elif page.startswith("4"):
    st.title("The audit: looks forgotten vs is forgotten")
    st.caption(f"{GLABEL[group]} · record {int(rec.idx)} · {LABEL[method]}")
    c1, c2 = st.columns(2)
    if trow is not None:
        passed = (trow.acc_before - trow.acc_after <= 2) and (trow.loss_after > trow.loss_before)
        c1.metric("What the method claims (traditional test)", "Forgotten ✓" if passed else "Not forgotten ✗")
    verdict = "n/a"
    if lira is not None:
        lr = lira[(lira.group == group) & (lira.target_pos == pos) & (lira.method == method) & (lira.seed == 0)]
        if method == "sisa":
            verdict = "n/a (exact by design; tested by backdoor)"
        elif len(lr) and not bool(lr.iloc[0].auditable):
            verdict = "Not auditable (no measurable memory of this person)"
        elif len(lr):
            verdict = "Forgotten ✓" if bool(lr.iloc[0].forgotten) else "NOT forgotten ✗"
    c2.metric("What the LiRA audit finds", verdict)
    st.markdown("**LiRA** compares the deleted model with 16 reference models, half of which saw this person and "
                "half of which never did, and asks which group it resembles. The **backdoor test** hides a trigger "
                "in 50 records, deletes them, and checks whether the trigger still works.")
    if audit is not None:
        t = audit[audit.group == group].copy()
        t["method"] = t.method.map(LABEL)
        cols = {"self_metric_pass": "Passes own test", "lira_forgotten": "LiRA: forgotten",
                "backdoor_forgotten": "Backdoor: forgotten", "disagreement_rate": "Claims ✓ but LiRA ✗",
                "top10_leak": "Found in top 10"}
        st.dataframe(t[["method"] + list(cols)].rename(columns=cols).style.format(
            {v: (lambda x: pct(x)) for v in cols.values()}), width="stretch", hide_index=True)
    if (FIGS / "adult_audit.png").exists():
        st.image(str(FIGS / "adult_audit.png"), width="stretch")

# ------------------------------------------------------------------ page 5
elif page.startswith("5"):
    st.title("Defences: can the leak be reduced?")
    st.markdown("Every defence is judged on **two axes at once**: does the leak go down, and is the forgetting kept? "
                "Accuracy is reported alongside.")
    noise = load_csv("adult_output_noise.csv")
    if noise is not None:
        st.subheader("Output noise")
        sigmas = sorted(noise.sigma.unique())
        sig = st.select_slider("Noise σ added to every released probability", options=sigmas, value=sigmas[0])
        t = noise[(noise.sigma == sig)]
        c1, c2, c3 = st.columns(3)
        c1.metric("Exact retrain: unusual person in top 10",
                  pct(t[(t.group == "trial_unusual") & (t.method == "retrain_matched")].top10.mean()))
        c2.metric("Relabel: unusual person in top 10",
                  pct(t[(t.group == "trial_unusual") & (t.method == "relabel")].top10.mean()))
        c3.metric("Accuracy of released predictions", pct(t.heldout_acc.iloc[0], 1))
        st.caption("Noise is added when predictions are released, so the model itself (and what it forgot) is unchanged. "
                   "An attacker who can repeat the same query many times could average the noise away.")
    bat = load_csv("adult_batching_summary.csv")
    if bat is not None:
        st.subheader("Batched deletion")
        ks = sorted(bat.k.unique())
        k = st.select_slider("Deletions applied together (k)", options=ks, value=ks[0])
        t = bat[bat.k == k].copy()
        t["method"] = t.method.map(LABEL)
        st.dataframe(t[["method", "singling_out", "detection_auc", "lira_forgotten"]]
                     .rename(columns={"singling_out": "Target in top 10", "detection_auc": "Batch detection AUC",
                                      "lira_forgotten": "LiRA: forgotten"})
                     .style.format({"Target in top 10": pct, "Batch detection AUC": "{:.2f}", "LiRA: forgotten": pct}),
                     width="stretch", hide_index=True)
        st.caption("Batching hides WHO asked to be forgotten among k people; the attacker may still see THAT a group was deleted.")
    reg = load_csv("adult_regularisation_summary.csv")
    if reg is not None:
        st.subheader("Regularisation (memorise less in the first place)")
        st.dataframe(reg[["setting", "gap_points", "test_acc", "mia_auc", "top10"]]
                     .rename(columns={"setting": "Setting", "gap_points": "Train–test gap (pts)", "test_acc": "Test accuracy",
                                      "mia_auc": "MIA AUC", "top10": "Exact retrain: target in top 10"})
                     .style.format({"Train–test gap (pts)": "{:.1f}", "Test accuracy": lambda v: pct(v, 1),
                                    "MIA AUC": "{:.3f}", "Exact retrain: target in top 10": pct}),
                     width="stretch", hide_index=True)
    for f, cap in [("adult_defence_noise.png", "Output noise"), ("adult_defence_batching.png", "Batching"),
                   ("adult_defence_regularisation.png", "Regularisation")]:
        if (FIGS / f).exists():
            st.markdown(f"**{cap}**")
            st.image(str(FIGS / f), width="stretch")
    if noise is None and bat is None and reg is None:
        st.info("Defence results not packaged yet: run notebook 08, then notebook 07 again.")

# ------------------------------------------------------------------ page 6
else:
    st.title("All results")
    if paradox is not None:
        st.subheader("The paradox table (100 deletions per group)")
        for g in GLABEL:
            t = paradox[paradox.group == g].copy()
            t["method"] = t.method.map(LABEL)
            st.markdown(f"**{GLABEL[g]}s**")
            st.dataframe(t[["method", "self_metric_pass", "top10_rate", "median_rank", "mean_acc_drop", "cost_vs_retrain"]]
                         .rename(columns={"self_metric_pass": "Passes own test", "top10_rate": "Found in top 10",
                                          "median_rank": "Median rank", "mean_acc_drop": "Acc. drop (pts)",
                                          "cost_vs_retrain": "Cost vs retrain"})
                         .style.format({"Passes own test": pct, "Found in top 10": pct, "Median rank": "{:.0f}",
                                        "Acc. drop (pts)": "{:.2f}", "Cost vs retrain": "{:.3f}"}),
                         width="stretch", hide_index=True)
    figs = [("adult_top10.png", "Top-10 rate per method (95% CI)"),
            ("adult_rank_cdf.png", "How high the deleted record ranks"),
            ("adult_ranking_vs_baseline.png", "Ranking attack vs single-model attacker"),
            ("adult_leak_vs_confidence.png", "Which records leak"),
            ("adult_audit.png", "Claims vs audits")]
    for f, cap in figs:
        if (FIGS / f).exists():
            st.markdown(f"**{cap}**")
            st.image(str(FIGS / f), width="stretch")
    if backdoor is not None:
        st.subheader("Backdoor group test (averaged over seeds)")
        b = backdoor.copy()
        b["method"] = b.method.map(lambda m: LABEL.get(m, m))
        st.dataframe(b, width="stretch", hide_index=True)
    if tests is not None:
        with st.expander("Statistical tests (Wilcoxon / Mann-Whitney, Holm-corrected)"):
            st.dataframe(tests, width="stretch", hide_index=True)
st.sidebar.divider()
st.sidebar.caption("RVCE AIML project · UCI Adult · results precomputed in Google Colab")
