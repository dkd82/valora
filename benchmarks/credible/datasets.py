"""Publication datasets for the credible benchmark (never used for tuning).

All five are downloaded from their public sources; nothing is redistributed by this repository.
MASSIVE is deliberately absent: it was used to choose library defaults (see ../DATASETS.md).
"""

from __future__ import annotations

import gzip
import io
import json
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

POOL_MAX, TEST_MAX = 3000, 2000

LICENSES = {
    "clinc150": "CC BY 3.0 (clinc/clinc_oos)",
    "banking77": "CC BY 4.0 (PolyAI/banking77)",
    "tweets_fr": "CC BY 3.0 (mteb/tweet_sentiment_multilingual, french)",
    "alloprof_fr": "MIT (mteb/AlloProfClusteringS2S)",
    "bitext_en": "CDLA-Sharing-1.0 (bitext customer support, 27k)",
}
LANGS = {"clinc150": "en", "banking77": "en", "tweets_fr": "fr", "alloprof_fr": "fr", "bitext_en": "en"}

HF = "https://huggingface.co/datasets"
URLS = {
    "clinc/train.parquet": f"{HF}/clinc/clinc_oos/resolve/main/plus/train-00000-of-00001.parquet",
    "clinc/test.parquet": f"{HF}/clinc/clinc_oos/resolve/main/plus/test-00000-of-00001.parquet",
    "clinc/domains.json": "https://raw.githubusercontent.com/clinc/oos-eval/master/data/domains.json",
    "banking/train.parquet": f"{HF}/PolyAI/banking77/resolve/main/data/train-00000-of-00001.parquet",
    "banking/test.parquet": f"{HF}/PolyAI/banking77/resolve/main/data/test-00000-of-00001.parquet",
    "tweets/train.jsonl.gz": f"{HF}/mteb/tweet_sentiment_multilingual/resolve/main/train/french.jsonl.gz",
    "tweets/test.jsonl.gz": f"{HF}/mteb/tweet_sentiment_multilingual/resolve/main/test/french.jsonl.gz",
    "allo/test.parquet": f"{HF}/mteb/AlloProfClusteringS2S/resolve/main/data/test-00000-of-00001.parquet",
    "bitext/all.csv": f"{HF}/bitext/Bitext-customer-support-llm-chatbot-training-dataset/resolve/main/Bitext_Sample_Customer_Support_Training_Dataset_27K_responses-v11.csv",
}

CLINC_DOMAINS = [
    "banking", "credit_cards", "kitchen_and_dining", "home", "auto_and_commute", "travel",
    "utility", "work",
]
# Author-made grouping of the 77 BANKING77 intents into 7 routing teams (same as the earlier
# public benchmark, so numbers stay comparable).
BANKING_TEAMS = {
    "cards": [
        "activate_my_card", "apple_pay_or_google_pay", "atm_support", "card_about_to_expire",
        "card_acceptance", "card_arrival", "card_delivery_estimate", "card_linking",
        "card_not_working", "card_payment_fee_charged", "card_payment_not_recognised",
        "card_payment_wrong_exchange_rate", "card_swallowed", "compromised_card",
        "contactless_not_working", "declined_card_payment", "disposable_card_limits",
        "get_disposable_virtual_card", "get_physical_card", "getting_spare_card",
        "getting_virtual_card", "lost_or_stolen_card", "order_physical_card",
        "pending_card_payment", "reverted_card_payment?", "supported_cards_and_currencies",
        "virtual_card_not_working", "visa_or_mastercard",
    ],
    "transfers": [
        "beneficiary_not_allowed", "cancel_transfer", "declined_transfer", "failed_transfer",
        "pending_transfer", "receiving_money", "transfer_fee_charged", "transfer_into_account",
        "transfer_not_received_by_recipient", "transfer_timing",
        "balance_not_updated_after_bank_transfer",
    ],
    "top_ups": [
        "automatic_top_up", "pending_top_up", "top_up_by_bank_transfer_charge",
        "top_up_by_card_charge", "top_up_by_cash_or_cheque", "top_up_failed", "top_up_limits",
        "top_up_reverted", "topping_up_by_card", "verify_top_up",
        "balance_not_updated_after_cheque_or_cash_deposit",
    ],
    "withdrawals": [
        "cash_withdrawal_charge", "cash_withdrawal_not_recognised", "declined_cash_withdrawal",
        "pending_cash_withdrawal", "wrong_amount_of_cash_received",
    ],
    "currencies": [
        "exchange_charge", "exchange_rate", "exchange_via_app", "fiat_currency_support",
        "wrong_exchange_rate_for_cash_withdrawal",
    ],
    "account_identity": [
        "age_limit", "change_pin", "country_support", "edit_personal_details",
        "lost_or_stolen_phone", "passcode_forgotten", "pin_blocked", "terminate_account",
        "unable_to_verify_identity", "verify_my_identity", "verify_source_of_funds",
        "why_verify_identity",
    ],
    "refunds_fees": [
        "Refund_not_showing_up", "request_refund", "direct_debit_payment_not_recognised",
        "extra_charge_on_statement", "transaction_charged_twice",
    ],
}


def fetch(root: Path) -> None:
    for rel, url in URLS.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            req = urllib.request.Request(url, headers={"User-Agent": "valora-benchmark"})
            path.write_bytes(urllib.request.urlopen(req, timeout=120).read())
    for name, api in (
        ("clinc/intent_names.json", "clinc/clinc_oos"),
        ("banking/intent_names.json", "PolyAI/banking77"),
    ):
        path = root / name
        if not path.exists():
            info = json.load(
                urllib.request.urlopen(f"https://datasets-server.huggingface.co/info?dataset={api}")
            )["dataset_info"]
            feats = (info.get("plus") or info["default"])["features"]
            key = "intent" if "intent" in feats else "label"
            path.write_text(json.dumps(feats[key]["names"]))


def _sample(df: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    if len(df) <= n:
        return df.reset_index(drop=True)
    return df.sample(n=n, random_state=seed).reset_index(drop=True)


def load(name: str, root: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (pool, test) DataFrames with columns ``text`` and ``label``. Fixed seeds."""
    fetch(root)
    if name == "clinc150":
        names = json.loads((root / "clinc/intent_names.json").read_text())
        domains = json.loads((root / "clinc/domains.json").read_text())
        intent_to_domain = {i: d for d, ints in domains.items() if d in CLINC_DOMAINS for i in ints}
        parts = []
        for split in ("train", "test"):
            df = pd.read_parquet(root / f"clinc/{split}.parquet")
            df["label"] = df["intent"].map(lambda i: intent_to_domain.get(names[i]))
            parts.append(df.dropna(subset=["label"])[["text", "label"]])
        return _sample(parts[0], POOL_MAX, 0), _sample(parts[1], TEST_MAX, 1)
    if name == "banking77":
        names = json.loads((root / "banking/intent_names.json").read_text())
        team = {i: t for t, ints in BANKING_TEAMS.items() for i in ints}
        parts = []
        for split in ("train", "test"):
            df = pd.read_parquet(root / f"banking/{split}.parquet")
            df["label"] = df["label"].map(lambda i: team[names[i]])
            parts.append(df[["text", "label"]])
        return _sample(parts[0], POOL_MAX, 0), _sample(parts[1], TEST_MAX, 1)
    if name == "tweets_fr":
        out = []
        for split in ("train", "test"):
            with gzip.open(root / f"tweets/{split}.jsonl.gz", "rt", encoding="utf-8") as fh:
                df = pd.read_json(io.StringIO(fh.read()), lines=True)
            out.append(df[["text", "label"]].assign(label=lambda d: d["label"].astype(str)))
        return out[0], out[1]
    if name == "alloprof_fr":
        raw = pd.read_parquet(root / "allo/test.parquet")
        df = pd.DataFrame({
            "text": [s for row in raw.sentences for s in row],
            "label": [lab for row in raw.labels for lab in row],
        })
        rng = np.random.default_rng(0)
        test_idx = []
        for lab, grp in df.groupby("label"):
            idx = grp.index.to_numpy()
            k = max(1, int(round(0.3 * len(idx))))
            test_idx.extend(rng.choice(idx, size=k, replace=False))
        test_mask = df.index.isin(test_idx)
        return df[~test_mask].reset_index(drop=True), df[test_mask].reset_index(drop=True)
    if name == "bitext_en":
        df = pd.read_csv(root / "bitext/all.csv")[["instruction", "category"]]
        df = df.rename(columns={"instruction": "text", "category": "label"})
        rng = np.random.default_rng(0)
        order = rng.permutation(len(df))
        cut = int(0.8 * len(df))
        return _sample(df.iloc[order[:cut]], POOL_MAX, 0), _sample(df.iloc[order[cut:]], TEST_MAX, 1)
    raise ValueError(name)


NAMES = list(LICENSES)
