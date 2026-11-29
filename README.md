# The Forgetting Paradox — interactive demo

Can deleting your data from a machine-learning model make you *easier* to find?
This app shows the results of our RVCE AIML project: six machine-unlearning methods,
a ranking attack that tries to identify who was deleted, and an independent audit (LiRA + backdoor)
of whether each method really forgot.

All heavy computation was done in Google Colab (notebooks 01–06). The app only reads the saved
results in `data/` and `figures/`, so it starts in seconds and needs no GPU.

## Run it on your own computer
```bash
pip install -r requirements.txt
streamlit run streamlit_app.py
```

## Pages
1. **The problem** — the question and the headline numbers
2. **Delete a record** — pick a person and a method; see what the deletion did
3. **The attack** — where the deleted person ranks among 1,000 candidates
4. **The audit** — what the method claims vs what LiRA / the backdoor test find
5. **Defences** — output noise, batching, regularisation on both axes
6. **All results** — tables and figures
