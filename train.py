"""按数据依赖顺序训练基础、双目标、周度和反馈模型。"""
from quant import baseline as base

def main():
    n=base.SNAPSHOT
    data=base.ROOT/'data'/'numerai8'/str(n)
    for name in ['features.json','train.parquet','validation.parquet','live.parquet','live_example_preds.csv']:
        if not (data/name).is_file():
            raise FileNotFoundError(data/name)
    if (base.ROOT/'交付'/'Neovrix Quant'/str(n)).exists():
        raise FileExistsError('已有训练结果，请另设 NEOVRIX_HOME 目录。')
    from quant import dual_target,weekly,feedback
    base.run(n)
    dual_target.train_dual()
    weekly.train_weekly()
    feedback.train_feedback()

if __name__=='__main__':main()
