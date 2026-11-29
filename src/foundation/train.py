from common.data_load import load_splits, make_loaders
dfs = load_splits()
train_dl, val_dl, test_dl = make_loaders(dfs, bs=8, seed=0)   # bs=4 for ChangeStar