import ast
import numpy as np
import pandas as pd
from sklearn.preprocessing import MultiLabelBinarizer
from src.config import INTENT_CLASSES, RAW_DATA_PATH


def _parse_intent_set(val):
    """Safely convert Set_Fingerprint entries into Python lists."""
    if isinstance(val, (list, tuple, set, np.ndarray)):
        return list(val)
    if isinstance(val, str):
        try:
            parsed = ast.literal_eval(val)
            return list(parsed) if isinstance(parsed, (list, tuple, set)) else [val]
        except (ValueError, SyntaxError):
            return [val]
    return []


def load_ssh_dataset(path=RAW_DATA_PATH, add_binary_intents=True):
    """Load the SSH attacks parquet dataset with parsed timestamps and binary labels."""
    df = pd.read_parquet(path)

    print(df.columns)

    if "firsts_timestamp" in df.columns:
        df["firsts_timestamp"] = pd.to_datetime(df["firsts_timestamp"], utc=True)

    if "full_session" in df.columns:
        df["full_session"] = df["full_session"].fillna("").astype(str)

    if "Set_Fingerprint" in df.columns:
        df["intents_list"] = df["Set_Fingerprint"].apply(_parse_intent_set)
        df["num_intents"] = df["intents_list"].apply(len)

        if add_binary_intents:
            mlb = MultiLabelBinarizer(classes=INTENT_CLASSES)
            intent_matrix = mlb.fit_transform(df["intents_list"])
            intent_df = pd.DataFrame(
                intent_matrix,
                columns=[f"intent_{c.lower().replace(' ', '_')}" for c in INTENT_CLASSES],
                index=df.index,
            )
            df = pd.concat([df, intent_df], axis=1)

    return df


load_ssh_dataset()
