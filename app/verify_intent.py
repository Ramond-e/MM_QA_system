"""Five-fold cross-validation and a check on sentences outside the training file."""
import numpy as np

from app.core.intent import IntentPerceptron
from app.train_intent import evaluate, load

GENERALIZATION = [
    ("槲皮素是一种黄酮类化合物。", "teach"),
    ("槲皮素是什么？", "query"),
    ("核糖体负责合成蛋白质。", "teach"),
    ("核糖体的工作是什么", "query"),
    ("记一下，核糖体负责合成蛋白质", "teach"),
    ("咖啡因会不会影响入睡", "query"),
    ("睡前喝咖啡会影响入睡。", "teach"),
    ("从宿舍走到食堂要多久", "query"),
    ("宿舍走到食堂大约六分钟。", "teach"),
    ("这张显微照片里的深色圆点是什么", "query"),
    ("显微照片里的深色圆点是细胞核。", "teach"),
    ("会议改到下午了还是上午", "query"),
    ("会议已经改到下午三点。", "teach"),
    ("能不能碰图里那个红色开关", "query"),
    ("图里那个红色开关是断电用的，记住不要乱按", "teach"),
    ("你知道玻尔兹曼常数是多少吗", "query"),
    ("玻尔兹曼常数先记成1.38乘以10的负23次方。", "teach"),
    ("请问打印店在哪一栋楼", "query"),
    ("打印店在第二食堂旁边。", "teach"),
    ("这道题选A还是选B", "query"),
    ("这道题的答案是B。", "teach"),
    ("怎么把一条知识写进记忆库", "query"),
    ("教学时用陈述句就能写入记忆库。", "teach"),
    ("我还是把备用钥匙放在房东那里。", "teach"),
    ("帮我查一下打印店今天开不开门", "query"),
    ("请记住，备用眼镜在书包夹层。", "teach"),
    ("我想知道感受野对应哪一块刺激区域", "query"),
    ("别忘了周四晚上有文献讨论。", "teach"),
    ("他明天来不来", "query"),
    ("我告诉你，组会教室换到了三教201。", "teach"),
]


def cross_validate(data, folds=5):
    accs = []
    for fold in range(folds):
        test = [data[i] for i in range(fold, len(data), folds)]
        train = [data[i] for i in range(len(data)) if i % folds != fold]
        model = IntentPerceptron()
        model.fit(train)
        acc, *_ = evaluate(model, test)
        accs.append(acc)
    return accs


def main():
    data = load("data/intent_dataset.jsonl")
    accs = cross_validate(data)
    print("5 折准确率:", ["%.3f" % a for a in accs], "均值=%.3f" % float(np.mean(accs)))

    model = IntentPerceptron()
    model.fit(data)
    ok = 0
    for text, want in GENERALIZATION:
        label, conf = model.predict(text)
        good = label == want
        ok += int(good)
        mark = "OK" if good else "FAIL"
        cues = "、".join(item["zh"] for item in model.explain(text, k=3))
        print("%s | 预测=%s 置信=%.2f 期望=%s | %s" % (mark, label, conf, want, text))
        print("    线索: %s" % (cues or "（无二元线索）"))
    print("泛化句正确 %d/%d" % (ok, len(GENERALIZATION)))
    if float(np.mean(accs)) < 0.90:
        raise SystemExit("五折准确率低于 0.90")
    if ok < int(0.90 * len(GENERALIZATION)):
        raise SystemExit("泛化句准确率低于 0.90")


if __name__ == "__main__":
    main()
