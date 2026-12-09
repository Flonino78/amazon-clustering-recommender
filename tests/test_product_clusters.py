import pandas as pd
from scipy.sparse import csr_matrix

from src.evaluation.runner import ItemFeatures
from src.models.product_clusters import ProductClusterRecommender


def test_catalogue_alignment_profiles_and_unseen_filter():
    ids = pd.Index(["X", "C", "A", "B", "D"])
    features = ItemFeatures(matrix=csr_matrix([[8,0],[0,2],[9,0],[9,1],[0,3]]),
                            item_ids=ids, feature_names=["category", "log_train_interaction_count:standardized"])
    train = pd.DataFrame({"user_id":["u","v","w","z","a","b"],
                          "parent_asin":["A","B","C","D","C","C"]})
    ranker = ProductClusterRecommender(n_clusters=2, include_popularity=False, prior_strength=.1)
    ranker.fit(train, features)
    assert set(ranker.cluster_for_) == set("ABCD")
    assert ranker.cluster_for_["A"] == ranker.cluster_for_["B"]
    assert ranker.cluster_for_["A"] != ranker.cluster_for_["C"]
    rec = ranker.recommend(["u","new"], ["A","B","C"], train, k=5)
    assert rec.loc[rec.user_id=="u","parent_asin"].tolist() == ["B","C"]
    assert rec.loc[rec.user_id=="new","parent_asin"].tolist() == ["C","A","B"]
