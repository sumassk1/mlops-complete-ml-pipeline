import os
import logging
import yaml
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

# ---------------- Logging Configuration ---------------- #

log_dir = "logs"
os.makedirs(log_dir, exist_ok=True)

logger = logging.getLogger("feature_engineering")
logger.setLevel(logging.DEBUG)

# Prevent duplicate handlers
if not logger.handlers:

    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.DEBUG)

    file_handler = logging.FileHandler(
        os.path.join(log_dir, "feature_engineering.log")
    )
    file_handler.setLevel(logging.DEBUG)

    formatter = logging.Formatter(
        "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    )

    console_handler.setFormatter(formatter)
    file_handler.setFormatter(formatter)

    logger.addHandler(console_handler)
    logger.addHandler(file_handler)


# ---------------- Utility Functions ---------------- #

def load_params(params_path: str) -> dict:
    """Load parameters from YAML file."""

    try:
        with open(params_path, "r") as file:
            params = yaml.safe_load(file)

        logger.debug("Parameters loaded from %s", params_path)
        return params

    except FileNotFoundError:
        logger.error("File not found: %s", params_path)
        raise

    except yaml.YAMLError as e:
        logger.error("YAML parsing error: %s", e)
        raise


def load_data(file_path: str) -> pd.DataFrame:
    """Load CSV data."""

    try:
        df = pd.read_csv(file_path)
        df.fillna("", inplace=True)

        logger.debug("Data loaded from %s", file_path)
        return df

    except pd.errors.ParserError as e:
        logger.error("CSV parsing error: %s", e)
        raise

    except Exception as e:
        logger.error("Error loading data: %s", e)
        raise


def apply_tfidf(
    train_data: pd.DataFrame,
    test_data: pd.DataFrame,
    max_features: int
):
    """Apply TF-IDF feature extraction."""

    try:

        vectorizer = TfidfVectorizer(max_features=max_features)

        X_train = train_data["text"]
        y_train = train_data["target"]

        X_test = test_data["text"]
        y_test = test_data["target"]

        X_train_tfidf = vectorizer.fit_transform(X_train)
        X_test_tfidf = vectorizer.transform(X_test)

        feature_names = vectorizer.get_feature_names_out()

        train_df = pd.DataFrame(
            X_train_tfidf.toarray(),
            columns=feature_names
        )
        train_df["target"] = y_train.values

        test_df = pd.DataFrame(
            X_test_tfidf.toarray(),
            columns=feature_names
        )
        test_df["target"] = y_test.values

        logger.debug("TF-IDF applied successfully.")

        return train_df, test_df

    except Exception as e:
        logger.error("Error during TF-IDF transformation: %s", e)
        raise


def save_data(df: pd.DataFrame, file_path: str):
    """Save dataframe as CSV."""

    try:
        os.makedirs(os.path.dirname(file_path), exist_ok=True)

        df.to_csv(file_path, index=False)

        logger.debug("Saved data to %s", file_path)

    except Exception as e:
        logger.error("Error saving data: %s", e)
        raise


# ---------------- Main Function ---------------- #

def main():

    try:
        params = load_params("params.yaml")
        max_features = params["feature_engineering"]["max_features"]

        train_data = load_data("./data/interim/train_processed.csv")
        test_data = load_data("./data/interim/test_processed.csv")

        train_df, test_df = apply_tfidf(
            train_data,
            test_data,
            max_features,
        )

        save_data(
            train_df,
            "./data/processed/train_tfidf.csv"
        )

        save_data(
            test_df,
            "./data/processed/test_tfidf.csv"
        )

        logger.info("Feature engineering completed successfully.")

    except Exception as e:
        logger.exception("Feature engineering failed.")
        print(f"Error: {e}")


if __name__ == "__main__":
    main()