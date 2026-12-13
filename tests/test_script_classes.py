"""Code written inside a class: the script check follows its methods and its fields."""
from leakdeflator.script import check_text

HEAD = '''import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

df = pd.read_csv("data.csv")
'''


def named(text: str, level: str = "found") -> set:
    return {f.rule for f in check_text(HEAD + text, strict=True) if f.level == level}


EXPERIMENT = '''class Experiment:
    def __init__(self, table):
        self.X = table.drop(columns=["y"])
        self.y = table["y"]

    def prepare(self):
        self.X = pd.DataFrame(StandardScaler().fit_transform(self.X))

    def run(self):
        X_train, X_test, y_train, y_test = train_test_split(self.X, self.y)
        model = %s.fit(X_train, y_train)
        return model.score(X_test, y_test)

'''
MODEL = "LogisticRegression()"
PIPELINE = "make_pipeline(StandardScaler(), LogisticRegression())"


def test_a_scaler_in_one_method_and_the_split_in_another():
    assert named(EXPERIMENT % MODEL + "e = Experiment(df)\ne.prepare()\nprint(e.run())\n") == {"S1"}


def test_the_same_class_without_the_early_scaler_is_clean():
    assert named(EXPERIMENT % PIPELINE + "e = Experiment(df)\nprint(e.run())\n") == set()


def test_a_method_that_is_never_called_does_nothing():
    assert named(EXPERIMENT % MODEL + "e = Experiment(df)\nprint(e.run())\n") == set()


FIELDS = '''class Data:
    def __init__(self, table):
        self.table = table

    def fill(self):
        self.table["age"] = self.table["age"].fillna(self.table["age"].mean())

    def split(self):
        X = self.table.drop(columns=["y"])
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(X, self.table["y"])

    def scale(self):
        scaler = StandardScaler().fit(self.X_train)
        self.X_train = scaler.transform(self.X_train)
        self.X_test = scaler.transform(self.X_test)

'''
USE = "model = LogisticRegression().fit(d.X_train, d.y_train)\nprint(model.score(d.X_test, d.y_test))\n"


def test_a_statistic_written_into_a_column_of_a_field():
    assert named(FIELDS + "d = Data(df)\nd.fill()\nd.split()\n" + USE) == {"S6"}


def test_fields_named_for_their_part_keep_their_role():
    assert named(FIELDS + "d = Data(df)\nd.split()\nd.scale()\n" + USE) == set()


def test_a_method_that_returns_the_parts():
    text = '''class Loader:
    def __init__(self, table):
        self.table = table

    def parts(self):
        X = pd.DataFrame(StandardScaler().fit_transform(self.table.drop(columns=["y"])))
        return train_test_split(X, self.table["y"])

X_train, X_test, y_train, y_test = Loader(df).parts()
model = LogisticRegression().fit(X_train, y_train)
print(model.score(X_test, y_test))
'''
    assert named(text) == {"S1"}


def test_a_method_of_a_parent_class_and_one_method_calling_another():
    text = '''class Base:
    def prepare(self):
        self.X = pd.DataFrame(StandardScaler().fit_transform(self.X))

class Study(Base):
    def __init__(self, table):
        self.X = table.drop(columns=["y"])
        self.y = table["y"]
        self.prepare()

    def run(self):
        X_train, X_test, y_train, y_test = train_test_split(self.X, self.y)
        return LogisticRegression().fit(X_train, y_train).score(X_test, y_test)

print(Study(df).run())
'''
    assert named(text) == {"S1"}


def test_a_transformer_of_the_users_own_in_a_pipeline_is_left_alone():
    text = '''class Clip(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        self.top_ = X.quantile(0.99)
        return self

    def transform(self, X):
        return X.clip(upper=self.top_, axis=1)

X = df.drop(columns=["y"])
y = df["y"]
X_train, X_test, y_train, y_test = train_test_split(X, y)
model = make_pipeline(Clip(), LogisticRegression()).fit(X_train, y_train)
print(model.score(X_test, y_test))
'''
    assert named(text) == set()
