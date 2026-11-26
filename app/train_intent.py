"""Train the intent perceptron and write data/intent.npz."""

import json

import numpy as np

from app.core.intent import FEATURE_NAMES, FEATURE_ZH, IntentPerceptron


def load(path):
    with open(path, encoding="utf-8") as fh:
        return [
            (row["text"], 1 if row["label"] == "query" else 0)
            for row in map(json.loads, fh)
        ]


def _split_stats(pred, gold):
    tp = sum(p == 1 and t == 1 for p, t in zip(pred, gold))
    fp = sum(p == 1 and t == 0 for p, t in zip(pred, gold))
    fn = sum(p == 0 and t == 1 for p, t in zip(pred, gold))
    tn = sum(p == 0 and t == 0 for p, t in zip(pred, gold))
    acc = (tp + tn) / max(1, len(gold))
    return acc, tp, fp, fn, tn


def evaluate(model, samples):
    pred = [1 if model.predict(text)[0] == "query" else 0 for text, _ in samples]
    gold = [target for _, target in samples]
    return _split_stats(pred, gold)


def main():
    data = load("data/intent_dataset.jsonl")
    rng = np.random.default_rng(0)
    order = rng.permutation(len(data))
    shuffled = [data[i] for i in order]
    k = int(0.8 * len(shuffled))
    train, test = shuffled[:k], shuffled[k:]

    heldout = IntentPerceptron()
    train_err = heldout.fit(train)
    acc, tp, fp, fn, tn = evaluate(heldout, test)
    print("特征数=%d（无 n-gram 词表）" % len(FEATURE_NAMES))
    print("训练错误=%d  测试数=%d  准确率=%.3f" % (train_err, len(test), acc))
    print("混淆: TP=%d FP=%d FN=%d TN=%d" % (tp, fp, fn, tn))

    final = IntentPerceptron()
    final_err = final.fit(data)
    final.save("data/intent.npz")
    print("全量训练错误=%d  已写入 data/intent.npz" % final_err)
    print("权重（正值偏向提问，负值偏向教学）:")
    ranked = sorted(range(len(FEATURE_NAMES)), key=lambda i: abs(final.w[i]), reverse=True)
    for i in ranked:
        print("  %-16s %+ .3f  %s" % (FEATURE_NAMES[i], final.w[i], FEATURE_ZH[FEATURE_NAMES[i]]))
    print("  bias             %+ .3f" % final.b)


if __name__ == "__main__":
    main()
