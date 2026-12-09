from types import SimpleNamespace
import pandas as pd

from src.models.title_tfidf import TitleTfidfRecommender


def test_train_vocabulary_seen_filter_and_popularity_fallback():
    train = pd.DataFrame({'parent_asin': ['a','b','c','c','d'], 'user_id': list('uvwxy')})
    products = pd.DataFrame({'title':['rare extra','racing blue','mario red','mario kart','']},
                            index=['outside','c','b','a','d'])
    model = TitleTfidfRecommender().fit(train, SimpleNamespace(products=products))
    assert 'extra' not in model.vectorizer_.vocabulary_
    rec = model.recommend(['u','cold'], ['d','b','c','a'], train, k=3)
    assert rec[rec.user_id=='u'].parent_asin.tolist() == ['b','c','d']
    assert rec[rec.user_id=='cold'].parent_asin.tolist() == ['c','a','b']
