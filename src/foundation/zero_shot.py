names = ["s1_s1c1_vitl", "s9_s9c1_vitb"]

from tqdm.auto import tqdm


def evaluate_changestar(df, thr=0.9, tmp="tmp_tif"):
    os.makedirs(tmp, exist_ok=True)
    tp = fp = fn = 0
    for i in tqdm(range(len(df))):
        r = df.iloc[i]
        save_tif(r["pre_image"],  f"{tmp}/pre.tif",  r["bounds"], r["res"])
        save_tif(r["post_image"], f"{tmp}/post.tif", r["bounds"], r["res"])
        pred = detector.predict(f"{tmp}/pre.tif", f"{tmp}/post.tif", threshold=thr)["change_map"].astype(bool)
        gt = np.asarray(to_pil(r["label"]).convert("L")) > 0
        assert pred.shape == gt.shape, (pred.shape, gt.shape)
        tp += (pred & gt).sum(); fp += (pred & ~gt).sum(); fn += (~pred & gt).sum()
    return dict(iou=tp / (tp + fp + fn + 1e-9),
                f1=2 * tp / (2 * tp + fp + fn + 1e-9),
                precision=tp / (tp + fp + 1e-9),
                recall=tp / (tp + fn + 1e-9))

for n in names:
    try:
        detector = ChangeStarDetection(model_name=n)
        result = evaluate_changestar(val_df[:10])
    except RuntimeError as e:
        print(n, "failed to load:", str(e).splitlines()[1][:100])
        continue
    print(n, result)